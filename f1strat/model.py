"""Lap-time model.

    LapTimeFC[d, r, lap] = b[d, r] + f(Compound, TyreLife, RaceProgress, TrackTemp, Circuit, Season, ...)

* ``b[d, r]`` is a per driver-race intercept: car + driver pace on the day. It shifts
  every strategy equally, so it is a nuisance parameter for strategy and is not
  predicted from features. (In the old notebook "Red Bull is fast" dominated the
  feature importances, which says nothing about strategy.)
* ``f`` captures what differs *between strategies*: compound offsets, degradation,
  track evolution, temperature.

``f`` and ``b`` are fitted by backfitting: alternate between fitting ``f`` on ``y − b``
and re-estimating ``b`` as the median of ``y − f``. Unlike the old target (lap time
minus a per-compound median) this keeps the pace gap between compounds, which is
what decides strategies.

Two ``f`` implementations share the interface:

* ``hier``: hierarchical ridge regression. Compound offset and linear degradation at
  three levels (global → circuit → individual race), each level shrunk towards the
  one above, plus a global quadratic "cliff" term, track evolution and temperature.
  For a race not in the training data the race level is zero and predictions fall
  back to circuit history; :mod:`f1strat.weekend` fills the race level from practice.
* ``xgb``: gradient-boosted trees on the same inputs (more flexible, no shrinkage
  structure, cannot be updated from practice except through a residual correction).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS

CATEGORICAL = ["Compound", "Circuit", "Season", "Team"]
NUMERIC = ["TyreLife", "RaceProgress", "TrackTemp"]
GROUP = ["SessionKey", "DriverNumber"]

XGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.04,
    max_depth=5,
    min_child_weight=50,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_lambda=5.0,
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=4,
    n_jobs=-1,
    random_state=42,
)

# Ridge penalties for the hierarchical model (larger = more shrinkage towards the
# level above). Units: the design uses TyreLife/10, so slopes are seconds per 10 laps.
HIER_PENALTY = {
    "g": 1e-3,       # global terms: effectively unpenalised
    "g_cliff": 50.0,
    "g_progc": 300.0,  # compound x race progress (weakly identified: hards mostly run late)
    "s_progc": 300.0,
    "s_off": 100.0,  # season-level compound offsets
    "s_deg": 100.0,  # season-level degradation slopes
    "c_off": 300.0,  # circuit-level compound offsets
    "c_deg": 300.0,  # circuit-level degradation slopes
    "c_prog": 300.0,
    "r_off": 600.0,  # race-level compound offsets
    "r_deg": 600.0,  # race-level degradation slopes
    "k_off": 100.0,  # Pirelli compound number (C1..C6) offsets, shared across circuits
    "k_deg": 100.0,  # ... and degradation slopes
    "r_prog": 1.0,   # per-race lap trend (fuel burn + track evolution), nearly free
    "t_off": 200.0,  # team x compound offset per season (some cars suit some compounds)
    "t_deg": 200.0,  # team x compound degradation per season (tyre-friendly cars)
    "g_fuelwear": 1e-3,   # tyre wear x fuel load, per compound (global)
    "s_fuelwear": 100.0,  # ... per season, shrunk to the global effect
    "g_fresh": 1e-3,      # first flying lap on a set, per compound
    "s_fresh": 100.0,     # ... per season
}

# Optional model terms (LapModel.terms):
#  "race_prog": each race gets its own lap-number trend. Fuel burn and track evolution are
#     the same for every strategy, so they cancel when strategies are compared; but if the
#     fixed fuel correction is wrong for a race, the leftover trend leaks into the tyre
#     degradation estimates (tyre age and lap number rise together within a stint). A free
#     per-race trend soaks it up. Fuel and track evolution can't be separated from lap times
#     alone, so their sum is what's estimated (reported by ``LapModel.lap_trend``).
#  "team": team x compound offset and degradation per season, shrunk to the field. Applied
#     to a race through RaceSetup.team (no team = the average car).
#  "fuel_wear": tyre wear rate that depends on fuel load, per compound and season: tyre life
#     x remaining-fuel fraction. The data says stints lose much less per lap early in the race
#     (heavy car, managed pace: ~0.03 s/lap) than late (~0.06 s/lap); the base model has one
#     wear rate for the whole race, so it over-rates long late stints and under-rates long
#     opening ones.
#     NOT default: it fits laps better but picks worse strategies (rolling evaluation,
#     scored against common oracles). Much of the "low early wear" is drivers managing pace
#     in the opening stint whatever tyre they're on; the term credits it to the tyre and
#     starts flipping S-H into H-S. A shared (all-compound) version was no better.
#  "fresh": the first flying lap on a set (after the out-lap) is quicker than the smooth
#     tyre-life curve, per compound: the fresh-tyre peak that makes undercuts work. In
#     training it is the lap with TyreLife = age at stint start + 2; in the tyre grid (no
#     stint start) it is TyreLife == 2, i.e. new sets. Lap 2 of the race is excluded (heavy,
#     bunched field: slow for everyone, whatever the tyres).
#     NOT default: 0.2-0.4 s per stop, closes a third of the undercut under-prediction, but
#     picks don't improve (rolling evaluation, under base and fresh oracles).
TERMS = ("race_prog", "team", "fuel_wear", "fresh")

DIRTY_AIR_S = 1.5   # gap to the car ahead below which a lap counts as (partly) in dirty air


def compound_era(season) -> str:
    """Pirelli tyre ranges: 2026 brought new, narrower tyres with their own C-numbers."""
    return "B" if int(season) >= 2026 else "A"


def dirty_air(gap) -> np.ndarray:
    g = pd.to_numeric(pd.Series(gap), errors="coerce").to_numpy(float)
    return np.where(np.isnan(g), 0.0, np.clip((DIRTY_AIR_S - g) / DIRTY_AIR_S, 0.0, 1.0))

LIFE_SCALE = 10.0


def load_compounds(path=None) -> dict:
    """data/compounds.csv -> {"season|circuit|SOFT": "C5", ...} (Pirelli nominations)."""
    from .config import COMPOUNDS_PATH
    path = path or COMPOUNDS_PATH
    if not Path(path).exists():
        return {}
    t = pd.read_csv(path)
    return {f"{int(r.Season)}|{r.Circuit}|{c}": getattr(r, c)
            for r in t.itertuples(index=False) for c in DRY_COMPOUNDS if isinstance(getattr(r, c), str)}


def race_key(circuit, season) -> str:
    return f"{circuit}|{season}"


# --------------------------------------------------------------------------- design

def hier_design(df: pd.DataFrame, columns: dict[str, int] | None = None, coef: np.ndarray | None = None,
                terms: set | None = None):
    """Sparse design matrix for the hierarchical model.

    Returns (matrix, columns, penalty_kinds). With ``columns`` given (prediction),
    features not seen during fitting are dropped, i.e. they get coefficient 0. With
    ``coef`` as well, returns the prediction ``X @ coef`` directly without building the
    matrix (no scipy needed, which keeps the in-browser build small).
    """
    n = len(df)
    comp = df["Compound"].astype(str).to_numpy()
    circ = df["Circuit"].astype(str).to_numpy()
    rk = (df["Circuit"].astype(str) + "|" + df["Season"].astype(str)).to_numpy()
    life = df["TyreLife"].to_numpy(float) / LIFE_SCALE
    prog = df["RaceProgress"].to_numpy(float)
    temp = (df["TrackTemp"].to_numpy(float) - 35.0) / 10.0

    names, rows, vals, kinds = [], [], [], []
    idx = np.arange(n)

    def add(name_arr, v, kind):
        names.append(np.asarray(name_arr, dtype=object))
        rows.append(idx)
        vals.append(np.asarray(v, float))
        kinds.append(kind)

    add(np.char.add("g:off:", comp.astype(str)), np.ones(n), "g")
    add(np.char.add("g:life:", comp.astype(str)), life, "g")
    add(np.char.add("g:cliff:", comp.astype(str)), life ** 2, "g_cliff")
    add(np.full(n, "g:prog"), prog, "g")
    add(np.full(n, "g:temp"), temp, "g")
    add(np.char.add("g:templife:", comp.astype(str)), temp * life, "g")
    # Time lost following another car (fitted, so traffic is not mistaken for tyre
    # behaviour; strategy predictions assume clean air).
    if "IntervalAhead" in df:
        add(np.full(n, "g:dirty"), dirty_air(df["IntervalAhead"]), "g")
    # Pirelli compound number: "SOFT" is C3 at one race and C5 at another.
    if "CNum" in df:
        cn = df["CNum"].astype(str).to_numpy()
        era = np.array([compound_era(x) for x in df["Season"].to_numpy()])
        known = cn != "nan"
        key = np.char.add(np.char.add(era.astype(str), ":"), cn.astype(str))
        add(np.where(known, np.char.add("k:off:", key), "k:off:?"), known.astype(float), "k_off")
        add(np.where(known, np.char.add("k:life:", key), "k:life:?"), known * life, "k_deg")
    # Compound x race progress: fuel load and rubbering-in change how compounds compare
    # through the race, which is what makes stint order (S-H vs H-S) matter.
    add(np.char.add("g:progc:", comp.astype(str)), prog, "g_progc")
    # Season level: regulation eras (2026 cars/tyres) and yearly Pirelli constructions.
    sc = np.char.add(np.char.add(df["Season"].astype(str).to_numpy().astype(str), ":"), comp.astype(str))
    add(np.char.add("s:off:", sc), np.ones(n), "s_off")
    add(np.char.add("s:life:", sc), life, "s_deg")
    add(np.char.add("s:progc:", sc), prog, "s_progc")
    cc =np.char.add(np.char.add(circ.astype(str), ":"), comp.astype(str))
    add(np.char.add("c:off:", cc), np.ones(n), "c_off")
    add(np.char.add("c:life:", cc), life, "c_deg")
    add(np.char.add("c:prog:", circ.astype(str)), prog, "c_prog")
    rc = np.char.add(np.char.add(rk.astype(str), ":"), comp.astype(str))
    add(np.char.add("r:off:", rc), np.ones(n), "r_off")
    add(np.char.add("r:life:", rc), life, "r_deg")
    # optional terms: at fit time only those in ``terms``; at prediction all, and ``columns``
    # keeps whichever the model was trained with
    if terms is None or "race_prog" in terms:
        add(np.char.add("r:prog:", rk.astype(str)), prog, "r_prog")
    if terms is None or "fuel_wear" in terms:
        fuel = 1.0 - prog                     # fraction of the starting fuel still on board
        add(np.char.add("g:lifefuel:", comp.astype(str)), life * fuel, "g_fuelwear")
        add(np.char.add("s:lifefuel:", sc), life * fuel, "s_fuelwear")
    if terms is None or "fresh" in terms:
        tl = df["TyreLife"].to_numpy(float)
        age0 = df["TyreAgeAtStart"].fillna(0).to_numpy(float) if "TyreAgeAtStart" in df else np.zeros(n)
        lapn = df["LapNumber"].to_numpy(float) if "LapNumber" in df else np.full(n, 99.0)
        first = ((tl - age0 == 2) & (lapn > 2)).astype(float)   # not the race's own lap 2
        add(np.char.add("g:fresh:", comp.astype(str)), first, "g_fresh")
        add(np.char.add("s:fresh:", sc), first, "s_fresh")
    if (terms is None or "team" in terms) and "Team" in df:
        team = df["Team"].fillna("UNKNOWN").astype(str).to_numpy()
        tk = np.char.add(np.char.add(df["Season"].astype(str).to_numpy().astype(str), ":"),
                         np.char.add(np.char.add(team.astype(str), ":"), comp.astype(str)))
        add(np.char.add("t:off:", tk), np.ones(n), "t_off")
        add(np.char.add("t:life:", tk), life, "t_deg")

    all_names = np.concatenate(names)
    all_rows = np.concatenate(rows)
    all_vals = np.concatenate(vals)
    all_kinds = np.concatenate([np.full(n, k, dtype=object) for k in kinds])

    if columns is None:
        uniq, first = np.unique(all_names, return_index=True)
        columns = {name: i for i, name in enumerate(uniq)}
        penalty_kind = {name: all_kinds[j] for name, j in zip(uniq, first)}
    else:
        penalty_kind = None
    names_idx = pd.Index(list(columns.keys()))
    pos = names_idx.get_indexer(all_names)
    col_idx = np.where(pos >= 0, np.asarray(list(columns.values()))[np.maximum(pos, 0)], -1)
    keep = col_idx >= 0
    if coef is not None:
        return np.bincount(all_rows[keep], weights=all_vals[keep] * coef[col_idx[keep]], minlength=n)
    import scipy.sparse as sp
    X = sp.csr_matrix((all_vals[keep], (all_rows[keep], col_idx[keep])), shape=(n, len(columns)))
    return X, columns, penalty_kind


def ridge_solve(X, r, penalties: np.ndarray) -> np.ndarray:
    A = (X.T @ X).toarray() + np.diag(penalties)
    return np.linalg.solve(A, X.T @ r)


# --------------------------------------------------------------------------- model

@dataclass
class LapModel:
    kind: str = "hier"                      # "hier" | "xgb"
    use_team: bool = False
    n_backfit: int = 4
    terms: tuple = ()                       # optional hier terms, see TERMS
    params: dict = field(default_factory=lambda: dict(XGB_PARAMS))
    penalty: dict = field(default_factory=lambda: dict(HIER_PENALTY))
    categories: dict = field(default_factory=dict)
    max_tyre_life: dict = field(default_factory=dict)   # "circuit|compound" -> observed p99 TyreLife
    track_temp: dict = field(default_factory=dict)      # circuit -> median track temp
    booster: object | None = None
    compounds: dict = field(default_factory=dict)        # "season|circuit|COMPOUND" -> "C3"
    columns: dict | None = None
    coef: np.ndarray | None = None
    intercepts_: pd.Series | None = None

    # ------------------------------------------------------------------ prep
    @property
    def xgb_features(self) -> list[str]:
        return NUMERIC + [c for c in CATEGORICAL if self.use_team or c != "Team"]

    def _xgb_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in NUMERIC:
            X[c] = df[c].astype(float)
        for c in CATEGORICAL:
            if c == "Team" and not self.use_team:
                continue
            vals = df[c].astype(str) if c in df else pd.Series("UNKNOWN", index=df.index)
            X[c] = pd.Categorical(vals, categories=self.categories[c])
        return X[self.xgb_features]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        if "TrackTemp" not in d:
            d["TrackTemp"] = np.nan
        fallback = d["Circuit"].map(self.track_temp)
        if self.track_temp:
            fallback = fallback.fillna(float(np.median(list(self.track_temp.values()))))
        d["TrackTemp"] = d["TrackTemp"].astype(float).fillna(fallback).fillna(35.0)
        if self.compounds:
            key = d["Season"].astype(int).astype(str) + "|" + d["Circuit"].astype(str) + "|" + d["Compound"].astype(str)
            d["CNum"] = key.map(self.compounds)
        if "IntervalAhead" not in d:
            d["IntervalAhead"] = np.nan
        if "Team" not in d:
            d["Team"] = "UNKNOWN"
        return d

    # ------------------------------------------------------------------ fit
    def fit(self, laps: pd.DataFrame, verbose: bool = False, extra: pd.DataFrame | None = None,
            compounds: dict | None = None) -> "LapModel":
        """Fit on race laps; ``extra`` (sprints, practice long runs) adds tyre evidence
        but not tyre-life limits; ``compounds`` maps season|circuit|compound -> C-number."""
        races = laps[laps["IsClean"] & laps["Compound"].isin(DRY_COMPOUNDS)].copy()
        df = races
        if extra is not None and len(extra):
            ex = extra[extra["IsClean"].astype(bool) & extra["Compound"].isin(DRY_COMPOUNDS)]
            df = pd.concat([races, ex[[c for c in ex.columns if c in races.columns or c == "IntervalAhead"]]],
                           ignore_index=True)
        if compounds is not None:
            self.compounds = dict(compounds)
        df["TrackTemp"] = df["TrackTemp"].fillna(df.groupby("SessionKey")["TrackTemp"].transform("median"))
        self.categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL if c in df}
        self.categories.setdefault("Team", ["UNKNOWN"])
        df["Team"] = df["Team"].fillna("UNKNOWN") if "Team" in df else "UNKNOWN"
        q = races.groupby(["Circuit", "Compound"])["TyreLife"].quantile(0.99)
        self.max_tyre_life = {f"{a}|{b}": float(v) for (a, b), v in q.items()}
        for comp in DRY_COMPOUNDS:
            self.max_tyre_life[f"*|{comp}"] = float(races.loc[races["Compound"] == comp, "TyreLife"].quantile(0.95))
        # Per-season caps: tyre constructions/eras change how long a compound can run
        # (2026 softs run far longer than 2023-25 softs did).
        qs = races.groupby(["Season", "Compound"])["TyreLife"].quantile(0.95)
        self.max_tyre_life.update({f"season{a}|{b}": float(v) for (a, b), v in qs.items()})
        self.track_temp = races.groupby("Circuit")["TrackTemp"].median().to_dict()
        df = self.prepare(df)

        y = df["LapTimeFC"].to_numpy()
        groups = pd.MultiIndex.from_frame(df[GROUP])
        b = df.groupby(GROUP)["LapTimeFC"].transform("median").to_numpy()

        if self.kind == "hier":
            X, self.columns, kinds = hier_design(df, terms=set(self.terms))
            pen = np.array([self.penalty[kinds[n]] for n in sorted(self.columns, key=self.columns.get)])
        else:
            X = self._xgb_frame(df)

        for it in range(self.n_backfit):
            r = y - b
            if self.kind == "hier":
                self.coef = ridge_solve(X, r, pen)
                f = X @ self.coef
            else:
                import xgboost as xgb
                model = xgb.XGBRegressor(**self.params)
                model.fit(X, r)
                self.booster = model.get_booster()
                f = self.booster.inplace_predict(X)
            b = pd.Series(y - f, index=groups).groupby(level=[0, 1]).transform("median").to_numpy()
            if verbose:
                print(f"  backfit {it + 1}/{self.n_backfit}: in-sample MAE={np.abs(y - b - f).mean():.3f}s")

        self.intercepts_ = pd.Series(b, index=groups).groupby(level=[0, 1]).first()
        return self

    # ------------------------------------------------------------------ predict
    def predict_delta(self, df: pd.DataFrame) -> np.ndarray:
        """f(...) for arbitrary rows: lap-time delta relative to the driver-race intercept."""
        d = self.prepare(df)
        if self.kind == "hier":
            return hier_design(d, self.columns, self.coef)
        return self.booster.inplace_predict(self._xgb_frame(d))

    def fit_intercepts(self, laps: pd.DataFrame) -> pd.Series:
        df = laps[laps["IsClean"] & laps["Compound"].isin(DRY_COMPOUNDS)].copy()
        r = df["LapTimeFC"].to_numpy() - self.predict_delta(df)
        return pd.Series(r, index=pd.MultiIndex.from_frame(df[GROUP])).groupby(level=[0, 1]).median()

    def tyre_life_limit(self, circuit: str, compound: str, season: int | None = None) -> float:
        """Longest stint the data supports: the circuit's p99, or the season-wide p99 if
        that is longer (a new tyre era can run longer than circuit history shows). The season
        cap uses p95, the circuit cap p99."""
        lim = self.max_tyre_life.get(f"{circuit}|{compound}", self.max_tyre_life[f"*|{compound}"])
        if season is not None:
            lim = max(lim, self.max_tyre_life.get(f"season{season}|{compound}", 0.0))
        return float(lim)

    def team_correction(self, team: str | None, season: int) -> dict:
        """The team terms as a tyre correction {off: {compound: s}, slope: {compound: s per 10 laps}}
        (same form as a weekend correction; the web engine adds it to the race grid)."""
        out = {"off": {}, "slope": {}}
        if self.kind != "hier" or not team or not self.columns:
            return out
        for c in DRY_COMPOUNDS:
            k = f"{int(season)}:{team}:{c}"
            for name, dst in ((f"t:off:{k}", "off"), (f"t:life:{k}", "slope")):
                if name in self.columns:
                    out[dst][c] = float(self.coef[self.columns[name]])
        return out

    def lap_trend(self) -> pd.DataFrame:
        """Per race: the fitted lap trend over the race (s, start→finish) from the progress terms,
        i.e. what the fixed fuel correction missed plus track evolution."""
        if self.kind != "hier" or not self.columns:
            return pd.DataFrame()
        co = self.coefficients()
        g = co.get("g:prog", 0.0)
        rows = []
        for name, v in co.items():
            if name.startswith("r:prog:"):
                race = name[len("r:prog:"):]
                circ = race.split("|")[0]
                rows.append({"race": race, "trend_s": g + co.get(f"c:prog:{circ}", 0.0) + v})
        return pd.DataFrame(rows)

    def coefficients(self) -> pd.Series:
        """Named coefficients of the hierarchical model (for inspection)."""
        if self.kind != "hier":
            raise ValueError("only the hier model has named coefficients")
        return pd.Series(self.coef, index=sorted(self.columns, key=self.columns.get))

    # ------------------------------------------------------------------ io
    def save(self, model_path: Path, meta_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "kind": self.kind, "use_team": self.use_team, "n_backfit": self.n_backfit, "terms": list(self.terms),
            "params": self.params, "penalty": self.penalty, "categories": self.categories,
            "max_tyre_life": self.max_tyre_life, "track_temp": self.track_temp,
            "compounds": self.compounds,
        }
        if self.kind == "hier":
            meta["coef"] = self.coefficients().to_dict()
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if self.booster is not None:
            self.booster.save_model(str(model_path))

    @classmethod
    def load(cls, model_path: Path, meta_path: Path) -> "LapModel":
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        m = cls(kind=meta["kind"], use_team=meta["use_team"], n_backfit=meta["n_backfit"],
                params=meta["params"], penalty={**HIER_PENALTY, **meta.get("penalty", {})},
                terms=tuple(meta.get("terms", ())))
        m.categories = meta["categories"]
        m.max_tyre_life = meta["max_tyre_life"]
        m.track_temp = meta["track_temp"]
        m.compounds = meta.get("compounds", {})
        if m.kind == "hier":
            names = list(meta["coef"])
            m.columns = {n: i for i, n in enumerate(names)}
            m.coef = np.array([meta["coef"][n] for n in names])
        else:
            import xgboost as xgb
            m.booster = xgb.Booster()
            m.booster.load_model(str(model_path))
        return m
