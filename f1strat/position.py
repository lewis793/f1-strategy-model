"""Track position: how hard it is to overtake, and what an undercut is worth.

**Overtaking.** From the per-lap gaps (OpenF1 ``intervals``, sampled at the end of
each lap), every green lap on which a car starts within ``ATTACK_GAP`` of the car ahead
is an overtaking opportunity. It succeeded if the follower is ahead at the end of the
next lap. The probability is a logistic function of

* the follower's pace advantage on that lap (s/lap), from the lap model: each car's
  race intercept (its pace on the day) plus the tyre delta for its compound and tyre
  life, so a car on fresh softs behind a car on old hards has a large advantage;
* the gap at the start of the lap;
* a circuit term (Monaco vs Bahrain) and a season term (DRS until 2025, the 2026 cars'
  overtake mode), both ridge-shrunk.

Pit-lane passes and neutralised laps are excluded. Car order is taken from the gap to
the leader, which is consistent with the interval data; the position feed lags.

**Undercuts.** Pairs where a car pitted while within ``UNDERCUT_GAP`` of the car ahead,
which pitted 1–6 laps later. Gain = gap before − gap after both stops (positive = the
undercutting car gained). Success = it ended up ahead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS

ATTACK_GAP = 1.0        # s: within this at the start of a lap = an overtaking opportunity
UNDERCUT_GAP = 3.5      # s: the undercut target must be this close ahead before the stop
PEN_CIRCUIT = 8.0       # ridge on circuit logit offsets
PEN_SEASON = 4.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _order_frame(laps: pd.DataFrame) -> pd.DataFrame:
    """Per lap: each car's gap to the leader, the car directly ahead and the gap to it."""
    d = laps[["SessionKey", "Circuit", "Season", "TotalLaps", "LapNumber", "DriverNumber", "Driver",
              "GapToLeader", "IsPitInLap", "IsPitOutLap", "IsNeutralised", "Compound", "TyreLife",
              "RaceProgress", "TrackTemp", "Team"]].copy()
    d["GapToLeader"] = pd.to_numeric(d["GapToLeader"], errors="coerce")
    d = d.dropna(subset=["GapToLeader"]).sort_values(["SessionKey", "LapNumber", "GapToLeader"])
    g = d.groupby(["SessionKey", "LapNumber"])
    d["ahead"] = g["DriverNumber"].shift(1)
    d["gap_ahead"] = d["GapToLeader"] - g["GapToLeader"].shift(1)
    d["rank"] = g.cumcount() + 1
    return d


def overtake_data(laps: pd.DataFrame, model) -> pd.DataFrame:
    """One row per overtaking opportunity: gap, pace advantage, passed (0/1)."""
    d = _order_frame(laps)
    dry = d["Compound"].isin(DRY_COMPOUNDS)
    d["f"] = np.nan
    d.loc[dry, "f"] = model.predict_delta(d.loc[dry])
    b = model.intercepts_ if getattr(model, "intercepts_", None) is not None else model.fit_intercepts(laps)
    d["b"] = pd.Series(list(zip(d["SessionKey"], d["DriverNumber"]))).map(b).to_numpy()
    d["pace"] = d["b"] + d["f"]
    key = ["SessionKey", "LapNumber", "DriverNumber"]
    nxt = d[key + ["GapToLeader", "pace", "IsPitInLap", "IsPitOutLap", "IsNeutralised"]].copy()
    nxt["LapNumber"] -= 1                      # next lap's values, keyed by this lap
    nxt = nxt.rename(columns={c: c + "_n" for c in nxt.columns if c not in key})
    d = d.merge(nxt, on=key, how="inner")
    ahead = nxt.rename(columns={"DriverNumber": "ahead", **{c: c + "_a" for c in nxt.columns if c not in key}})
    d = d.merge(ahead, on=["SessionKey", "LapNumber", "ahead"], how="inner")
    ok = ((d["LapNumber"] >= 2) & (d["gap_ahead"] <= ATTACK_GAP) & (d["gap_ahead"] >= 0)
          & ~d["IsNeutralised"] & ~d["IsNeutralised_n"] & ~d["IsPitInLap_n"] & ~d["IsPitOutLap_n"]
          & ~d["IsPitInLap_n_a"] & ~d["IsPitOutLap_n_a"] & ~d["IsPitInLap"] & ~d["IsPitOutLap"]
          & d["pace_n"].notna() & d["pace_n_a"].notna())
    d = d[ok].copy()
    d["advantage"] = (d["pace_n_a"] - d["pace_n"]).clip(-3, 3)    # follower faster → positive
    d["passed"] = (d["GapToLeader_n"] < d["GapToLeader_n_a"]).astype(int)
    return d[["SessionKey", "Circuit", "Season", "LapNumber", "Driver", "DriverNumber", "ahead",
              "gap_ahead", "advantage", "passed"]].reset_index(drop=True)


@dataclass
class OvertakeModel:
    intercept: float = -2.5
    b_adv: float = 1.0
    b_gap: float = -1.0
    circuit: dict = field(default_factory=dict)
    season: dict = field(default_factory=dict)
    n: dict = field(default_factory=dict)          # opportunities per circuit
    rate: dict = field(default_factory=dict)       # raw pass rate per circuit
    lap_noise: float = 0.35                        # s, per-lap lap-time noise (robust std)
    lap1_gap: dict = field(default_factory=dict)   # median gap to leader after lap 1 by position

    @classmethod
    def fit(cls, laps: pd.DataFrame, model, n_iter: int = 30) -> "OvertakeModel":
        d = overtake_data(laps, model)
        circ = sorted(d["Circuit"].unique())
        seas = sorted(d["Season"].astype(int).unique())
        ci = d["Circuit"].map({c: i for i, c in enumerate(circ)}).to_numpy()
        si = d["Season"].astype(int).map({s: i for i, s in enumerate(seas)}).to_numpy()
        n = len(d)
        X = np.zeros((n, 3 + len(circ) + len(seas)))
        X[:, 0] = 1.0
        X[:, 1] = d["advantage"].to_numpy()
        X[:, 2] = d["gap_ahead"].to_numpy()
        X[np.arange(n), 3 + ci] = 1.0
        X[np.arange(n), 3 + len(circ) + si] = 1.0
        y = d["passed"].to_numpy(float)
        P = np.diag([1e-6, 1e-6, 1e-6] + [PEN_CIRCUIT] * len(circ) + [PEN_SEASON] * len(seas))
        w = np.zeros(X.shape[1])
        w[0] = np.log(y.mean() / (1 - y.mean()))
        for _ in range(n_iter):                     # Newton / IRLS with a ridge penalty
            p = _sigmoid(X @ w)
            grad = X.T @ (y - p) - P @ w
            H = X.T @ (X * (p * (1 - p))[:, None]) + P
            step = np.linalg.solve(H, grad)
            w += step
            if np.abs(step).max() < 1e-7:
                break
        m = cls(intercept=float(w[0]), b_adv=float(w[1]), b_gap=float(w[2]),
                circuit={c: float(w[3 + i]) for i, c in enumerate(circ)},
                season={str(s): float(w[3 + len(circ) + i]) for i, s in enumerate(seas)},
                n=d.groupby("Circuit").size().astype(int).to_dict(),
                rate=d.groupby("Circuit")["passed"].mean().astype(float).to_dict())
        clean = laps[laps["IsClean"] & laps["Compound"].isin(DRY_COMPOUNDS)]
        res = clean["LapTimeFC"].to_numpy() - model.predict_delta(clean) - pd.Series(
            list(zip(clean["SessionKey"], clean["DriverNumber"]))).map(
            model.intercepts_ if getattr(model, "intercepts_", None) is not None
            else model.fit_intercepts(laps)).to_numpy()
        res = res[np.isfinite(res)]
        m.lap_noise = float(1.4826 * np.median(np.abs(res - np.median(res))))
        g1 = pd.to_numeric(laps.loc[laps["LapNumber"] == 1, "GapToLeader"], errors="coerce")
        pos1 = laps.loc[laps["LapNumber"] == 1, "Position"]
        m.lap1_gap = {int(k): float(v) for k, v in g1.groupby(pos1).median().dropna().items()}
        return m

    def logit(self, circuit: str, season: int) -> float:
        return self.intercept + self.circuit.get(circuit, 0.0) + self.season.get(str(int(season)), 0.0)

    def p_pass(self, circuit: str, season: int, advantage, gap) -> np.ndarray:
        return _sigmoid(self.logit(circuit, season) + self.b_adv * np.asarray(advantage, float)
                        + self.b_gap * np.asarray(gap, float))

    def start_gaps(self, n: int) -> np.ndarray:
        """Typical gap to the leader after lap 1 for positions 1..n."""
        known = sorted(self.lap1_gap.items())
        if not known:
            return 0.6 * np.arange(n)
        xs, ys = zip(*known)
        return np.interp(np.arange(1, n + 1), xs, ys, right=ys[-1] + 0.5 * (n - xs[-1]))

    def table(self, season: int, advantage: float = 0.5, gap: float = 0.6) -> pd.DataFrame:
        rows = [{"Circuit": c, "opportunities": self.n.get(c, 0), "raw pass rate": self.rate.get(c),
                 "P(pass)": float(self.p_pass(c, season, advantage, gap))} for c in self.circuit]
        return pd.DataFrame(rows).sort_values("P(pass)")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "OvertakeModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["lap1_gap"] = {int(k): v for k, v in d.get("lap1_gap", {}).items()}
        return cls(**d)


# --------------------------------------------------------------------------- undercuts

def undercut_events(laps: pd.DataFrame) -> pd.DataFrame:
    """Undercut attempts: car A pits within ``UNDERCUT_GAP`` behind car B, B pits 1–6 laps later."""
    d = _order_frame(laps)
    gtl = d.set_index(["SessionKey", "LapNumber", "DriverNumber"])["GapToLeader"]
    neutral = laps.groupby(["SessionKey", "LapNumber"])["IsNeutralised"].any()
    stints = laps.dropna(subset=["Compound"]).groupby(["SessionKey", "DriverNumber", "Stint"]).agg(
        start=("LapNumber", "min"), end=("LapNumber", "max"), compound=("Compound", "first"),
        life_end=("TyreLife", "max"))
    stints = stints.reset_index()
    nxt = stints.copy()
    nxt["Stint"] -= 1
    stops = stints.merge(nxt[["SessionKey", "DriverNumber", "Stint", "compound"]].rename(
        columns={"compound": "new"}), on=["SessionKey", "DriverNumber", "Stint"])
    stops = stops.rename(columns={"end": "pit_lap", "compound": "old"})
    by_driver = {(r.SessionKey, r.DriverNumber): [] for r in stops.itertuples()}
    for r in stops.itertuples():
        by_driver[(r.SessionKey, r.DriverNumber)].append(r)
    info = d.set_index(["SessionKey", "LapNumber", "DriverNumber"])
    meta = laps.groupby("SessionKey").agg(Circuit=("Circuit", "first"), Season=("Season", "first"),
                                         TotalLaps=("TotalLaps", "first"))
    names = laps.groupby(["SessionKey", "DriverNumber"])["Driver"].first()
    rows = []
    for a in stops.itertuples():
        sk, k = a.SessionKey, int(a.pit_lap)
        try:
            row = info.loc[(sk, k - 1, a.DriverNumber)]
        except KeyError:
            continue
        b_num, gap0 = row["ahead"], row["gap_ahead"]
        if pd.isna(b_num) or not (0 < gap0 <= UNDERCUT_GAP):
            continue
        b_num = int(b_num)
        b_stop = next((s for s in by_driver.get((sk, b_num), []) if k + 1 <= s.pit_lap <= k + 6), None)
        if b_stop is None:
            continue
        kb = int(b_stop.pit_lap)
        if any(neutral.get((sk, L), False) for L in range(k - 1, kb + 3)):
            continue
        after = kb + 1
        try:
            gap1 = gtl[(sk, after, a.DriverNumber)] - gtl[(sk, after, b_num)]
        except KeyError:
            continue
        rows.append({"SessionKey": sk, "Circuit": meta.loc[sk, "Circuit"], "Season": int(meta.loc[sk, "Season"]),
                     "lap": k, "progress": k / meta.loc[sk, "TotalLaps"],
                     "undercutter": names.get((sk, a.DriverNumber)), "target": names.get((sk, b_num)),
                     "laps_later": kb - k, "gap_before": float(gap0), "gap_after": float(gap1),
                     "gain": float(gap0 - gap1), "success": bool(gap1 < 0),
                     "old_A": a.old, "new_A": a.new, "old_B": b_stop.old, "new_B": b_stop.new,
                     "age_A": int(a.life_end), "age_B": int(b_stop.life_end)})
    return pd.DataFrame(rows)


def undercut_summary(ev: pd.DataFrame, by: str = "Circuit", min_n: int = 3) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame()
    s = ev.groupby(by).agg(attempts=("gain", "size"), median_gain=("gain", "median"),
                           mean_gain=("gain", "mean"), success_rate=("success", "mean"),
                           median_gap_before=("gap_before", "median"))
    return s[s["attempts"] >= min_n].sort_values("median_gain", ascending=False)
