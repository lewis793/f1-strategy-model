"""Rolling-origin evaluation: before every test race, retrain on all earlier races only.

Compared with the single train/test split in :mod:`f1strat.evaluate` (16 races), this
tests on every dry race from ``start`` on (~45), each with a model that has seen exactly
what a team would have had before that weekend. Each model variant is scored on:

* **lap accuracy** – held-out MAE of lap times within each driver-race;
* **time lost** – each top-N finisher's pick (own tyre sets, SC risk) raced through the
  race's own tyre behaviour and real neutralisations vs the best plan with hindsight;
* **simulated positions** – the same picks in a simulation of the real field (track
  position, real safety cars), vs what the driver really ran;
* **a model-independent check** – did drivers whose real strategy matched the model's
  pick gain more places (lap 1 → finish) than those who didn't? Nothing here uses the
  model's view of the tyres to score the outcome, only real results, so it can't flatter
  the model. It is observational (drivers aren't randomly assigned strategies), so it is
  read alongside the others, with a bootstrap interval over races.

    python -m f1strat rolling                      # all variants (~20 min)
    python -m f1strat rolling --variants base,race_prog
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS
from .evaluate import (ORACLE_PENALTY, actual_strategies, clean_dry, metrics, pit_loss_lookup, race_result,
                       react_plan, realised_time, realised_windows, residuals)
from .model import LapModel, load_compounds
from .position import OvertakeModel
from .racesim import Car, TyreGrid, compare_strategies, field_from_race
from .safety import SCModel
from .strategy import Optimiser, RaceSetup
from .tyres import Inventory, driver_inventories
from .weekend import CalibratedModel, fit_correction, fit_practice_wear

VARIANTS: dict[str, tuple | dict] = {
    "base": (),
    "race_prog": ("race_prog",),
    "race_prog+team": ("race_prog", "team"),
    "team": ("team",),
    "fuel_wear": ("fuel_wear",),
    "practice": {"practice": True},
    "sc_constant": {"sc_phase": False},
    "fresh": ("fresh",),
}


def _spec(v) -> tuple[tuple, dict, bool]:
    """A variant is a tuple of terms, or {"terms": (...), "penalty": {kind: value},
    "practice": bool, "sc_phase": bool} (practice: calibrate wear rates on that weekend's
    practice long runs; sc_phase=False: constant safety-car hazard after lap 1)."""
    if isinstance(v, dict):
        return tuple(v.get("terms", ())), dict(v.get("penalty", {})), bool(v.get("practice", False))
    return tuple(v), {}, False


def _sc_phase(v) -> bool:
    return bool(v.get("sc_phase", True)) if isinstance(v, dict) else True


def stint_slopes(model, race: pd.DataFrame, min_laps: int = 8) -> pd.DataFrame:
    """Per stint with >= min_laps clean laps: the real lap-time slope vs tyre life
    (fuel-corrected, s/lap) and the model's. This is what decides stint lengths, and it is far
    more sensitive to tyre-wear and fuel modelling than overall lap error."""
    d = clean_dry(race)
    d = d.assign(f=model.predict_delta(d))
    rows = []
    for (drv, stint), g in d.groupby(["DriverNumber", "Stint"]):
        if len(g) < min_laps or g["TyreLife"].nunique() < min_laps:
            continue
        x = g["TyreLife"].to_numpy(float)
        a = np.polyfit(x, g["LapTimeFC"].to_numpy(float), 1)[0]
        p = np.polyfit(x, g["f"].to_numpy(float), 1)[0]
        rows.append({"Compound": g["Compound"].iloc[0], "laps": len(g), "actual": a, "pred": p,
                     "start_lap": int(g["LapNumber"].min())})
    out = pd.DataFrame(rows)
    if len(out):
        out["err"] = out["pred"] - out["actual"]
    return out


@dataclass
class RaceCtx:
    sk: int
    race: pd.DataFrame
    circuit: str
    season: int
    total: int
    temp: float
    pit_loss: float
    wins: list
    ev_list: list
    acts: pd.DataFrame
    invs: dict
    lap1: dict


def _ctx(sk, race, train_pits, events, sc, sessions) -> RaceCtx | None:
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    total = int(race["TotalLaps"].iloc[0])
    try:
        result = race_result(int(sk))
    except Exception:  # noqa: BLE001
        return None
    acts = actual_strategies(race)
    acts["pos"] = acts["DriverNumber"].map(result)
    acts["Team"] = acts["Driver"].map(race.groupby("Driver")["Team"].first())
    acts = acts.dropna(subset=["pos"]).sort_values("pos")
    acts = acts[acts["stints"].map(lambda st: all(c in DRY_COMPOUNDS for c, _ in st))]
    if len(acts) < 8:
        return None
    try:
        invs = driver_inventories(sessions[sk]) if sk in sessions else {}
    except Exception:  # noqa: BLE001
        invs = {}
    lap1 = race[race["LapNumber"] == 1].set_index("Driver")["Position"].to_dict()
    ev = events[events["SessionKey"] == sk]
    return RaceCtx(sk, race, circuit, season, total, float(race["TrackTemp"].median()),
                   pit_loss_lookup(train_pits, circuit, season), realised_windows(events, sk, sc),
                   [(int(e.start), int(e.end), e.kind) for e in ev.itertuples(index=False)], acts, invs, lap1)


def _race_variant(ctx: RaceCtx, model, sc, overtake, top_n: int, runs: int, oracle) -> tuple[dict, list[dict]]:
    """Scores for one race under one trained model. ``oracle`` (the race's own tyre
    behaviour) is shared by all variants: scoring each against an oracle built from itself
    favours whatever the variant already believes."""
    r = ctx.race
    lap = metrics(residuals(model, r))
    scen = {"windows": ctx.wins}
    cars = field_from_race(r, oracle, overtake)
    names = [c.name for c in cars]
    tg = TyreGrid(oracle, ctx.circuit, ctx.season, ctx.total, ctx.temp)
    drivers = []
    for _, a in ctx.acts.iterrows():
        inv = ctx.invs.get(int(a["DriverNumber"])) or Inventory.typical(True)
        setup = RaceSetup(ctx.circuit, ctx.season, ctx.total, ctx.pit_loss, track_temp=ctx.temp, inventory=inv,
                          team=a["Team"])
        ranked = Optimiser(model, setup).optimise(sc_model=sc)
        if ranked.empty:
            continue
        pick = ranked.iloc[0]["plan"]
        row = {"SessionKey": ctx.sk, "Season": ctx.season, "Circuit": ctx.circuit, "Driver": a["Driver"],
               "Team": a["Team"], "pos": int(a["pos"]), "lap1": ctx.lap1.get(a["Driver"]),
               "actual": a["strategy"], "pick": pick.name,
               "match_seq": pick.name == a["strategy"], "match_start": pick.name[0] == a["strategy"][0],
               "match_stops": pick.stops == a["strategy"].count("-")}
        if row["pos"] <= top_n and a["last_lap"] >= ctx.total - 1:
            o_opt = Optimiser(oracle, setup)
            best = o_opt.hindsight_best(scen)
            if best is not None:
                row["regret_pick"] = realised_time(o_opt, pick, ctx.wins) - best.time
                lengths = [list(x) for x in a["stints"]]
                lengths[-1][1] += ctx.total - sum(n for _, n in lengths)
                try:
                    row["regret_actual"] = o_opt.evaluate([tuple(x) for x in lengths], list(a["ages"]), scen).time - best.time
                except (ValueError, KeyError, IndexError):
                    pass
                if a["Driver"] in names and len(cars) >= 10:
                    idx = names.index(a["Driver"])
                    rp = react_plan(o_opt, pick, ctx.wins)
                    plans = {"actual": (cars[idx].stints, cars[idx].ages), "pick": (list(rp.stints), list(rp.ages))}
                    res = compare_strategies(cars, idx, plans, tg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                             sc_model=sc, events=ctx.ev_list, runs=runs, seed=ctx.sk % 10_000).set_index("strategy")
                    row["d_pos"] = float(res.loc["pick", "mean_pos"] - res.loc["actual", "mean_pos"])
        drivers.append(row)
    return {"SessionKey": ctx.sk, "Season": ctx.season, "Circuit": ctx.circuit, "MAE": lap["MAE"],
            "laps": lap["laps"]}, drivers


def run(laps: pd.DataFrame, pits: pd.DataFrame, events: pd.DataFrame, sessions: dict,
        variants: dict | None = None, start: str = "2025-01-01", top_n: int = 5, runs: int = 120,
        verbose: bool = True, fast: bool = False, oracle_terms: tuple = ()) -> dict:
    """``fast``: model fits + lap-level metrics only (lap error, stint slopes), no strategy
    scoring; ~3 s per race and variant, for sweeping model settings. ``oracle_terms``: terms of
    the model the common oracle is built from (default: the base model)."""
    variants = variants or VARIANTS
    compounds = load_compounds()
    practice = None
    if any(_spec(v)[2] for v in variants.values()):
        from .config import EXTRA_LAPS_PATH
        ex = pd.read_parquet(EXTRA_LAPS_PATH)
        practice = ex[ex["SessionName"].fillna("").str.startswith("Practice")]
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    tests = [sk for sk, d in order.items() if d >= pd.Timestamp(start, tz="UTC")]
    race_rows, driver_rows = [], []
    t0 = time.time()
    for i, sk in enumerate(tests, 1):
        race = laps[laps["SessionKey"] == sk]
        if len(clean_dry(race)) < 200:
            continue
        train = laps[dates < order[sk]]
        train_pits = pits[pits["SessionKey"].isin(set(train["SessionKey"]))]
        sc = SCModel.fit(train, events, train_pits)
        ctx = _ctx(sk, race, train_pits, events, sc, sessions)
        if ctx is None:
            continue
        ref = LapModel(kind="hier").fit(train, compounds=compounds)       # common oracle
        oref = LapModel(kind="hier", terms=tuple(oracle_terms)).fit(train, compounds=compounds) if oracle_terms else ref
        oracle = CalibratedModel(oref, fit_correction(oref, race, penalty=ORACLE_PENALTY))
        for name, v in variants.items():
            terms, pen, use_fp = _spec(v)
            if terms or pen:
                model = LapModel(kind="hier", terms=terms)
                model.penalty.update(pen)
                model.fit(train, compounds=compounds)
            else:
                model = ref
            if use_fp:
                fp = practice[practice["Weekend"] == sk]
                if not fp.empty:
                    model = CalibratedModel(model, fit_practice_wear(model, fp))
            sl = stint_slopes(model, race)
            slope_cols = {"slope_mae": float(sl["err"].abs().mean()) if len(sl) else np.nan,
                          "slope_bias": float(sl["err"].mean()) if len(sl) else np.nan, "stints": len(sl)}
            if fast:
                lap = metrics(residuals(model, race))
                race_rows.append({"SessionKey": sk, "Season": ctx.season, "Circuit": ctx.circuit, "MAE": lap["MAE"],
                                  "laps": lap["laps"], **slope_cols, "variant": name})
                continue
            overtake = OvertakeModel.fit(train, ref)
            sc_v = sc if _sc_phase(v) else SCModel.fit(train, events, train_pits, phase=False)
            rr, dd = _race_variant(ctx, model, sc_v, overtake, top_n, runs, oracle)
            race_rows.append({**rr, **slope_cols, "variant": name})
            driver_rows += [{**d, "variant": name} for d in dd]
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] {i}/{len(tests)} {ctx.season} {ctx.circuit}", flush=True)
    races = pd.DataFrame(race_rows)
    drivers = pd.DataFrame(driver_rows)
    if fast:
        return {"races": races, "drivers": drivers, "summary": summarise_fast(races)}
    return {"races": races, "drivers": drivers, "summary": summarise(races, drivers)}


def summarise_fast(races: pd.DataFrame, base: str = "base", n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Lap error and stint-slope error per variant, with the *paired* difference to ``base``
    (same races) and a 90% interval from resampling races: small but real gains show up here."""
    rng = np.random.default_rng(seed)
    w = races.pivot_table(index="SessionKey", columns="variant", values=["MAE", "slope_mae", "slope_bias"])
    rows = []
    for v in races["variant"].unique():
        row = {"variant": v, "races": int(w["slope_mae"][v].notna().sum()), "lap_MAE": w["MAE"][v].mean(),
               "slope_MAE": w["slope_mae"][v].mean(), "slope_bias": w["slope_bias"][v].mean()}
        if v != base and base in w["slope_mae"]:
            for k in ("MAE", "slope_mae"):
                d = (w[k][v] - w[k][base]).dropna().to_numpy()
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
                row[f"d_{k}"] = d.mean()
                row[f"d_{k}_lo"], row[f"d_{k}_hi"] = np.percentile(bs, [5, 95])
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def _boot_diff(d: pd.DataFrame, flag: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean residual place gain of drivers whose strategy matched minus those who didn't,
    with a 90% interval from resampling races."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("SessionKey")]

    def diff(gs):
        x = pd.concat(gs)
        a, b = x.loc[x[flag], "gain_resid"], x.loc[~x[flag], "gain_resid"]
        return a.mean() - b.mean() if len(a) and len(b) else np.nan

    point = diff(groups)
    bs = [diff([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]
    lo, hi = np.nanpercentile(bs, [5, 95])
    return float(point), float(lo), float(hi)


def summarise(races: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = drivers.copy()
    d["lap1"] = pd.to_numeric(d["lap1"], errors="coerce")
    d = d.dropna(subset=["lap1"])
    d["gain"] = d["lap1"] - d["pos"]
    # places gained depend heavily on where you start; compare like with like
    d["gain_resid"] = d["gain"] - d.groupby(["variant", "lap1"])["gain"].transform("mean")
    for v, g in d.groupby("variant", sort=False):
        r = races[races["variant"] == v]
        top = g.dropna(subset=["regret_pick"]) if "regret_pick" in g else g.iloc[:0]
        sim = g.dropna(subset=["d_pos"]) if "d_pos" in g else g.iloc[:0]
        seq = _boot_diff(g, "match_seq")
        start = _boot_diff(g, "match_start")
        rows.append({
            "variant": v, "races": r["SessionKey"].nunique(), "lap_MAE": (r["MAE"] * r["laps"]).sum() / r["laps"].sum(),
            "regret_median": top["regret_pick"].median(), "regret_mean": top["regret_pick"].mean(),
            "regret_actual_median": top["regret_actual"].median() if "regret_actual" in top else np.nan,
            "within_5s": (top["regret_pick"] <= 5).mean(),
            "sim_d_pos_mean": sim["d_pos"].mean(), "sim_d_pos_median": sim["d_pos"].median(),
            "sim_gain_half": (sim["d_pos"] < -0.5).mean(), "sim_lose_half": (sim["d_pos"] > 0.5).mean(),
            "match_seq": g["match_seq"].mean(), "match_start": g["match_start"].mean(),
            "followed_seq_gain": seq[0], "followed_seq_lo": seq[1], "followed_seq_hi": seq[2],
            "followed_start_gain": start[0], "followed_start_lo": start[1], "followed_start_hi": start[2],
            "drivers": len(g), "top_cases": len(top),
        })
    return pd.DataFrame(rows).set_index("variant")
