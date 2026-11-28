"""Model uncertainty: how sure is the tyre model, and what does that do to the plan?

The planner's P(best) so far only covers race randomness (safety cars). The tyre model
itself is estimated from ~90 races, and a different set of races would give a somewhat
different model. We refit it on races resampled with replacement (a bootstrap over
races, the unit that is actually independent) and express each refit, for one race, as a
small correction to the main model per compound:

    delta(c, lap, life) += off[c] + slope[c] · life / 10 + prog[c] · lap / N

(fitted by least squares over the race's lap × life grid; residual ~0.01–0.03 s/lap).
Corrections are tiny to store and the engine already applies them, so the browser can
re-run the planner once per replicate and show intervals on each strategy's time and a
P(best) that includes model uncertainty.

    python -m f1strat.uncertainty          # calibration on 2025-26 races (~30 min)

Result (2026-11-27, 200 cases / 40 races): with safety cars only, P(best) is
overconfident (says ~91%, right 66% of the time) and gives the hindsight-best strategy
0% in 21% of cases; with 20 refits it says ~88% → right 78%, 0% in 1% of cases; log score
+0.26 per case (+0.06 … +0.46).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS
from .model import LIFE_SCALE, LapModel, load_compounds
from .racesim import TyreGrid

N_BOOT = 20
LIFE_FIT = {"SOFT": 25, "MEDIUM": 35, "HARD": 45}   # lives the correction is fitted over


def resample_races(laps: pd.DataFrame, rng) -> pd.DataFrame:
    """Races drawn with replacement; a race drawn twice gets distinct session keys so its
    drivers get separate intercepts (the race-level tyre terms are shared, i.e. it simply
    counts double)."""
    keys = laps["SessionKey"].unique()
    pick = rng.choice(keys, len(keys))
    by = dict(tuple(laps.groupby("SessionKey")))
    return pd.concat([by[k].assign(SessionKey=f"{k}_{i}") for i, k in enumerate(pick)], ignore_index=True)


def bootstrap_models(laps: pd.DataFrame, n: int = N_BOOT, seed: int = 0, terms: tuple = (),
                     compounds=None) -> list[LapModel]:
    rng = np.random.default_rng(seed)
    compounds = compounds if compounds is not None else load_compounds()
    return [LapModel(kind="hier", terms=terms).fit(resample_races(laps, rng), compounds=compounds) for _ in range(n)]


def replicate_corrections(main, reps: list, circuit: str, season: int, total: int,
                          track_temp: float | None = None) -> list[dict]:
    """Each replicate model as a correction {off, slope, prog} to ``main`` for one race."""
    g0 = TyreGrid(main, circuit, season, total, track_temp).grid
    out = []
    for m in reps:
        g = TyreGrid(m, circuit, season, total, track_temp).grid
        corr = {"off": {}, "slope": {}, "prog": {}}
        for c in DRY_COMPOUNDS:
            if c not in g or c not in g0:
                continue
            lim = min(LIFE_FIT.get(c, 35), g[c].shape[1] - 1)
            y = (g[c] - g0[c])[1:total + 1, 1:lim + 1]
            laps_, lives = np.meshgrid(np.arange(1, total + 1), np.arange(1, lim + 1), indexing="ij")
            X = np.c_[np.ones(y.size), lives.ravel() / LIFE_SCALE, laps_.ravel() / total]
            ok = np.isfinite(y.ravel())
            beta, *_ = np.linalg.lstsq(X[ok], y.ravel()[ok], rcond=None)
            corr["off"][c], corr["slope"][c], corr["prog"][c] = (round(float(v), 4) for v in beta)
        out.append(corr)
    return out


def sequence_p_best(ranked: pd.DataFrame) -> pd.Series:
    """P(each compound sequence is best) from an optimiser ranking with SC scenarios:
    the plan-level P(best) summed over a sequence's pit-lap variants."""
    if ranked.empty:
        return pd.Series(dtype=float)
    if "p_best" not in ranked:
        return pd.Series({ranked.iloc[0]["strategy"]: 1.0})
    return ranked.groupby("strategy")["p_best"].sum()


def combined_p_best(rankings: list[pd.DataFrame]) -> pd.Series:
    """P(sequence best) over model replicates *and* safety-car scenarios: the average of
    each replicate's scenario P(best)."""
    ps = [sequence_p_best(r) for r in rankings if not r.empty]
    if not ps:
        return pd.Series(dtype=float)
    return (pd.concat(ps, axis=1).fillna(0.0).mean(axis=1)).sort_values(ascending=False)


# --------------------------------------------------------------------------- evaluation

def evaluate(start: str = "2025-01-01", n: int = N_BOOT) -> pd.DataFrame:
    """Calibration of P(best) on held-out races. Before each dry race since ``start``,
    retrain on earlier races; for each top-5 finisher compare the P(best) the planner gives
    the strategy that was best in hindsight (the race's own tyre behaviour and safety cars)
    with safety-car scenarios only vs. also averaged over ``n`` bootstrap refits."""
    import time
    from . import config
    from .evaluate import ORACLE_PENALTY, clean_dry
    from .fetch import finished_races
    from .rolling import _ctx
    from .safety import SCModel
    from .strategy import Optimiser, RaceSetup
    from .tyres import Inventory
    from .weekend import CalibratedModel, WeekendCorrection, fit_correction
    rows, t0 = [], time.time()
    laps = pd.read_parquet(config.LAPS_PATH); pits = pd.read_parquet(config.PIT_STOPS_PATH); ev = pd.read_parquet(config.EVENTS_PATH)
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    comp = load_compounds(); dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    for sk, d in order.items():
        if d < pd.Timestamp(start, tz="UTC"): continue
        race = laps[laps.SessionKey == sk]
        if len(clean_dry(race)) < 200: continue
        train = laps[dates < d]; tp = pits[pits.SessionKey.isin(set(train.SessionKey))]
        sc = SCModel.fit(train, ev, tp); ctx = _ctx(sk, race, tp, ev, sc, sessions)
        if ctx is None: continue
        main = LapModel(kind="hier").fit(train, compounds=comp)
        reps = bootstrap_models(train, n, seed=int(sk), compounds=comp)
        corrs = replicate_corrections(main, reps, ctx.circuit, ctx.season, ctx.total, ctx.temp)
        oracle = CalibratedModel(main, fit_correction(main, race, penalty=ORACLE_PENALTY))
        for _, a in ctx.acts.iterrows():
            if a["pos"] > 5 or a["last_lap"] < ctx.total - 1: continue
            setup = RaceSetup(ctx.circuit, ctx.season, ctx.total, ctx.pit_loss, track_temp=ctx.temp,
                              inventory=ctx.invs.get(int(a["DriverNumber"])) or Inventory.typical(True), team=a["Team"])
            best = Optimiser(oracle, setup).hindsight_best({"windows": ctx.wins})
            if best is None: continue
            r0 = Optimiser(main, setup).optimise(sc_model=sc)
            rb = [Optimiser(CalibratedModel(main, WeekendCorrection(off=c["off"], slope=c["slope"], prog=c["prog"])), setup).optimise(sc_model=sc)
                  for c in corrs]
            p_sc, p_all = sequence_p_best(r0), combined_p_best(rb)
            gaps = [r.set_index("strategy")["time"].groupby(level=0).min() for r in rb if not r.empty]
            G = pd.concat(gaps, axis=1)
            G = G - G.min(axis=0)                                   # each replicate: gap to its best
            seq0 = r0.iloc[0]["strategy"]
            rows.append({"sk": sk, "drv": a["Driver"], "best": best.name, "pick": seq0,
                         "p_sc_best": float(p_sc.get(best.name, 0.0)), "p_all_best": float(p_all.get(best.name, 0.0)),
                         "p_sc_pick": float(p_sc.get(seq0, 0.0)), "p_all_pick": float(p_all.get(seq0, 0.0)),
                         "pick_gap_lo": float(G.loc[seq0].quantile(0.05)) if seq0 in G.index else np.nan,
                         "pick_gap_hi": float(G.loc[seq0].quantile(0.95)) if seq0 in G.index else np.nan,
                         "pick_best_frac": float((G.loc[seq0] == 0).mean()) if seq0 in G.index else np.nan})
        print(f"[{time.time()-t0:4.0f}s] {ctx.circuit} {ctx.season}", flush=True)
    return pd.DataFrame(rows)


def calibration(r: pd.DataFrame, floor: float = 0.01, n: int = 4000, seed: int = 0) -> dict:
    d = np.log(r["p_all_best"].clip(floor, 1)) - np.log(r["p_sc_best"].clip(floor, 1))
    per = d.groupby(r["sk"]).mean().to_numpy()
    rng = np.random.default_rng(seed)
    bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
    hit = r["pick"] == r["best"]
    out = {"cases": len(r), "log_score_sc": float(np.log(r["p_sc_best"].clip(floor, 1)).mean()),
           "log_score_all": float(np.log(r["p_all_best"].clip(floor, 1)).mean()),
           "diff": float(d.mean()), "diff_lo": float(np.percentile(bs, 5)), "diff_hi": float(np.percentile(bs, 95)),
           "zero_sc": float((r["p_sc_best"] < 1e-6).mean()), "zero_all": float((r["p_all_best"] < 1e-6).mean()),
           "pick_hit": float(hit.mean())}
    for k in ("sc", "all"):
        b = pd.cut(r[f"p_{k}_pick"], [0, .2, .4, .6, .8, 1.01])
        out[f"reliability_{k}"] = (pd.DataFrame({"pred": r[f"p_{k}_pick"], "hit": hit}).groupby(b, observed=True)
                                   .agg(n=("hit", "size"), pred=("pred", "mean"), hit=("hit", "mean")).round(3)
                                   .reset_index(drop=True).to_dict("records"))
    return out


if __name__ == "__main__":
    import json
    from . import config
    res = evaluate()
    res.to_parquet(config.EVAL_DIR / "rolling" / "uncertainty.parquet", index=False)
    print(json.dumps(calibration(res), indent=1))
