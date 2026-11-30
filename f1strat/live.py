"""Live races, step 1: learning this race's tyre behaviour from its own laps.

During a race, every completed lap says something about how the tyres behave today. The
question for live re-planning is whether that makes the rest-of-race predictions better
than the pre-race model (history, optionally calibrated on practice). Here we replay past
races: at lap k we fit a per-compound offset + wear correction on laps 1..k only
(``in_race_correction``; the same ridge form as the practice calibration, with each
driver's own intercept) and score the predictions for laps k+1..N.

    python -m f1strat.live              # evaluation on the 2025-26 races (~10 min)

Result (2026-11-28, 43 races): weak shrinkage hurts (penalty 3-10 over-fits the opening
laps, which are driven differently). Practice calibration + in-race correction with
penalty 300 (``LIVE_PENALTY``) is best: from 35% race distance on, rest-of-race lap error
-0.003 / -0.010 / -0.015 s at 35 / 50 / 65% and wear-rate error -0.003…-0.005 s/lap
(intervals exclude zero from 50%). A real but small gain (2-3%); the wear-rate part comes
mostly from practice. Live value will have to come mainly from race state (neutralisations,
rivals' stops, track position), not from re-learning the tyres.

Step 2, closed-loop replay (``evaluate_replay``, 2026-11-28, top-5 finishers of 40 races, 200
cases, common oracle, real neutralisations, nothing about the future known): time lost vs the
hindsight best, median / mean:
  pre-race plan reacting to each neutralisation   1.24 / 4.49 s
  live re-planning every lap, pre-race model      1.87 / 4.56 s
  live re-planning + in-race tyre learning        1.90 / 4.28 s   (vs reacting: -0.21 s, -0.79 … +0.32)
In races with neutralisations live + learning is -0.24 s (-0.55 … +0.04; within 5 s 68% vs 64%);
in green races it moves stops by a lap or two for nothing. So, on time alone, live
re-planning adds little over a good pre-race plan that reacts to safety cars. The earlier
pre-race yardstick re-planned with every neutralisation known (median 0.28 s): that was
hindsight, fixed in ``evaluate.realised_time``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import clean_dry
from .weekend import CalibratedModel, fit_correction

FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8)
PENALTIES = (3.0, 10.0, 30.0, 100.0)
LIVE_PENALTY = 300.0   # in-race correction strength used live (see module docstring)
MIN_STINT_LAPS = 8


def in_race_correction(model, race: pd.DataFrame, k: int, penalty: float = LIVE_PENALTY):
    """``model`` corrected with this race's clean laps up to and including lap ``k``."""
    past = race[race["LapNumber"] <= k]
    corr = fit_correction(model, past, penalty={"r_off": penalty, "r_deg": penalty})
    return CalibratedModel(model, corr)


def future_scores(model, race: pd.DataFrame, k: int) -> dict:
    """Prediction quality on laps after ``k``: lap-shape error (residual after each
    driver's own median over those laps) and the wear-rate error of stints that start
    after ``k`` (slope of lap time vs tyre life, s/lap)."""
    fut = clean_dry(race[race["LapNumber"] > k])
    if len(fut) < 50:
        return {}
    fut = fut.assign(f=model.predict_delta(fut))
    r = fut["LapTimeFC"] - fut["f"]
    r = r - r.groupby(fut["DriverNumber"]).transform("median")
    errs = []
    for (_, _), g in fut.groupby(["DriverNumber", "Stint"]):
        start = race[(race["DriverNumber"] == g["DriverNumber"].iloc[0]) & (race["Stint"] == g["Stint"].iloc[0])]["LapNumber"].min()
        if start <= k or len(g) < MIN_STINT_LAPS or g["TyreLife"].nunique() < MIN_STINT_LAPS:
            continue
        x = g["TyreLife"].to_numpy(float)
        errs.append(np.polyfit(x, g["f"].to_numpy(float), 1)[0] - np.polyfit(x, g["LapTimeFC"].to_numpy(float), 1)[0])
    return {"lap_mae": float(r.abs().mean()), "laps": int(len(fut)),
            "slope_mae": float(np.mean(np.abs(errs))) if errs else np.nan, "stints": len(errs)}


def evaluate_learning(start: str = "2025-01-01", fractions=FRACTIONS, penalties=PENALTIES,
                      verbose: bool = True) -> pd.DataFrame:
    """Rolling: before each race since ``start`` train on earlier races; at each lap
    fraction compare pre-race / practice-calibrated / in-race-corrected predictions of the
    rest of the race."""
    import time
    from . import config
    from .model import LapModel, load_compounds
    from .weekend import fit_practice_wear
    laps = pd.read_parquet(config.LAPS_PATH)
    extra = pd.read_parquet(config.EXTRA_LAPS_PATH) if config.EXTRA_LAPS_PATH.exists() else pd.DataFrame()
    prac = extra[extra["SessionName"].fillna("").str.startswith("Practice")] if len(extra) else extra
    comp = load_compounds()
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    rows, t0 = [], time.time()
    for sk, d in order.items():
        if d < pd.Timestamp(start, tz="UTC"):
            continue
        race = laps[laps["SessionKey"] == sk]
        if len(clean_dry(race)) < 200:
            continue
        model = LapModel(kind="hier").fit(laps[dates < d], compounds=comp)
        fp = prac[prac["Weekend"] == sk] if len(prac) else prac
        fp_model = CalibratedModel(model, fit_practice_wear(model, fp)) if len(fp) else None
        n = int(race["TotalLaps"].iloc[0])
        for f in fractions:
            k = int(round(f * n))
            base = {"SessionKey": sk, "Circuit": race["Circuit"].iloc[0], "Season": int(race["Season"].iloc[0]),
                    "frac": f, "k": k}
            variants = {"pre-race": model}
            if fp_model is not None:
                variants["practice"] = fp_model
            for p in penalties:
                variants[f"in-race p{p:g}"] = in_race_correction(model, race, k, p)
                if fp_model is not None:
                    variants[f"practice + in-race p{p:g}"] = in_race_correction(fp_model, race, k, p)
            for name, m in variants.items():
                sc = future_scores(m, race, k)
                if sc:
                    rows.append({**base, "variant": name, **sc})
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] {race['Circuit'].iloc[0]} {int(race['Season'].iloc[0])}", flush=True)
    return pd.DataFrame(rows)


def summarise_learning(r: pd.DataFrame, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per lap fraction and variant: mean errors and the paired change vs pre-race (90%
    interval from resampling races)."""
    rng = np.random.default_rng(seed)
    out = []
    for (f, v), g in r.groupby(["frac", "variant"]):
        row = {"frac": f, "variant": v, "races": g["SessionKey"].nunique(), "lap_mae": g["lap_mae"].mean(),
               "slope_mae": g["slope_mae"].mean()}
        base = r[(r["frac"] == f) & (r["variant"] == "pre-race")].set_index("SessionKey")
        gg = g.set_index("SessionKey")
        for col in ("lap_mae", "slope_mae"):
            d = (gg[col] - base[col].reindex(gg.index)).dropna().to_numpy()
            if len(d) and v != "pre-race":
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
                row[f"d_{col}"], row[f"d_{col}_lo"], row[f"d_{col}_hi"] = d.mean(), *np.percentile(bs, [5, 95])
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- step 2: live policy replay

REFIT_EVERY = 5          # laps between in-race tyre refits


def live_policy(models_at, setup, total: int, windows: list, sc_model=None, first_compound: str | None = None,
                first_age: int = 0, trace: list | None = None, react_only: bool = False, start_plan=None):
    """Drive one car through a race with the live planner: every lap, re-plan from the
    current state with the model of that lap (``models_at(lap)``) and the neutralisation
    running at that lap, and stop when the best option stops this lap. Returns the
    Strategy actually driven (stints, ages) and the number of plan changes.

    ``react_only``: keep the current plan (``start_plan``, else the pre-race best) and
    re-plan only on laps under a neutralisation, knowing only that neutralisation: how a
    pre-race plan is driven today. In both modes no future neutralisation is known."""
    from .strategy import Optimiser, Strategy
    opt_cache: dict = {}

    def opt_for(lap):
        key = models_at(lap, key_only=True)
        if key not in opt_cache:
            opt_cache[key] = Optimiser(models_at(lap), setup)
        return opt_cache[key]

    o1 = opt_for(1)
    if first_compound is None:
        pre = o1.optimise(sc_model=sc_model)
        p0 = pre.iloc[0]["plan"]
        first_compound, first_age = p0.stints[0][0], (p0.ages[0] if p0.ages else 0)
    stints, ages = [[first_compound, 1, total]], [first_age]
    changes, last_plan = 0, None
    plan = start_plan
    lap = 2
    while lap <= total:
        cur = [w for w in windows if w[0] <= lap <= w[1]]
        driven = Strategy([tuple(s) for s in stints], 0.0, list(ages))
        if react_only and plan is not None and not cur:
            top = plan
        else:
            opts = opt_for(lap).live_options(driven, lap, windows=cur, sc_model=None if cur else sc_model)
            if opts.empty:
                break
            top = opts.iloc[0]["plan"]
            plan = top
        if trace is not None:
            trace.append({"lap": lap, "sc": bool(cur), "top": top.label, "stops": [e for e in top.pit_laps if e >= lap]})
        if last_plan is not None and top.name != last_plan:
            changes += 1
        last_plan = top.name
        i = len(stints) - 1
        end = top.stints[i][2]
        if end <= lap and i + 1 < len(top.stints):          # stop at the end of this lap
            stints[i][2] = lap
            c, s, e = top.stints[i + 1]
            stints.append([c, lap + 1, total])
            ages.append(top.ages[i + 1] if len(top.ages) > i + 1 else 0)
        lap += 1
    return Strategy([tuple(s) for s in stints], 0.0, list(ages)), changes


def evaluate_replay(start: str = "2025-01-01", top_n: int = 5, verbose: bool = True, limit: int | None = None,
                    races: list | None = None, drivers: list | None = None, traces: dict | None = None) -> pd.DataFrame:
    """Closed-loop replay of the live planner on every dry race since ``start`` (models
    trained on earlier races only): for each top-``top_n`` finisher, the strategy the live
    planner would have driven, scored with the common oracle (base model + the race's own
    tyre behaviour) and the real neutralisations, next to the pre-race pick (re-planning at
    the first neutralisation), the driver's actual strategy and the hindsight best."""
    import time
    from . import config
    from .evaluate import ORACLE_PENALTY
    from .fetch import finished_races
    from .model import LapModel, load_compounds
    from .rolling import _ctx
    from .safety import SCModel
    from .strategy import Optimiser, RaceSetup
    from .tyres import Inventory
    from .weekend import fit_practice_wear
    laps = pd.read_parquet(config.LAPS_PATH)
    pits = pd.read_parquet(config.PIT_STOPS_PATH)
    ev = pd.read_parquet(config.EVENTS_PATH)
    extra = pd.read_parquet(config.EXTRA_LAPS_PATH) if config.EXTRA_LAPS_PATH.exists() else pd.DataFrame()
    prac = extra[extra["SessionName"].fillna("").str.startswith("Practice")] if len(extra) else extra
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    comp = load_compounds()
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    tests = [sk for sk, d in order.items() if d >= pd.Timestamp(start, tz="UTC") and (races is None or sk in races)][:limit]
    rows, t0 = [], time.time()
    for sk in tests:
        race = laps[laps["SessionKey"] == sk]
        if len(clean_dry(race)) < 200:
            continue
        train = laps[dates < order[sk]]
        tp = pits[pits["SessionKey"].isin(set(train["SessionKey"]))]
        sc = SCModel.fit(train, ev, tp)
        ctx = _ctx(sk, race, tp, ev, sc, sessions)
        if ctx is None:
            continue
        model = LapModel(kind="hier").fit(train, compounds=comp)
        fp = prac[prac["Weekend"] == sk] if len(prac) else prac
        base = CalibratedModel(model, fit_practice_wear(model, fp)) if len(fp) else model
        oracle = CalibratedModel(model, fit_correction(model, race, penalty=ORACLE_PENALTY))
        live_models: dict = {}

        def models_at(lap, key_only=False, _race=race, _base=base, _cache=live_models):
            k = (lap - 1) // REFIT_EVERY * REFIT_EVERY        # last refit lap (0 = pre-race)
            if key_only:
                return k
            if k not in _cache:
                _cache[k] = _base if k < REFIT_EVERY else in_race_correction(_base, _race, k)
            return _cache[k]

        scen = {"windows": ctx.wins}
        for _, a in ctx.acts.iterrows():
            if a["pos"] > top_n or a["last_lap"] < ctx.total - 1 or (drivers and a["Driver"] not in drivers):
                continue
            inv = ctx.invs.get(int(a["DriverNumber"])) or Inventory.typical(True)
            setup = RaceSetup(ctx.circuit, ctx.season, ctx.total, ctx.pit_loss, track_temp=ctx.temp, inventory=inv,
                              team=a["Team"])
            oo = Optimiser(oracle, setup)
            best = oo.hindsight_best(scen)
            if best is None:
                continue
            pre = Optimiser(base, setup).optimise(sc_model=sc)
            if pre.empty:
                continue
            pick = pre.iloc[0]["plan"]
            try:
                tr = [] if traces is not None else None
                kw = dict(sc_model=sc, first_compound=pick.stints[0][0], first_age=pick.ages[0] if pick.ages else 0)
                fixed = (lambda lap, key_only=False, _b=base: 0 if key_only else _b)
                driven, changes = live_policy(models_at, setup, ctx.total, ctx.wins, trace=tr, **kw)
                if traces is not None:
                    traces[(sk, a["Driver"])] = tr
                t_live = oo.evaluate(driven.lengths, driven.ages, scen).time
                d_nl, _ = live_policy(fixed, setup, ctx.total, ctx.wins, **kw)
                t_nolearn = oo.evaluate(d_nl.lengths, d_nl.ages, scen).time
                d_re, _ = live_policy(fixed, setup, ctx.total, ctx.wins, react_only=True, start_plan=pick, **kw)
                t_react = oo.evaluate(d_re.lengths, d_re.ages, scen).time
            except (ValueError, KeyError, IndexError, RuntimeError):
                continue
            lengths = [list(x) for x in a["stints"]]
            lengths[-1][1] += ctx.total - sum(n for _, n in lengths)
            try:
                t_act = oo.evaluate([tuple(x) for x in lengths], list(a["ages"]), scen).time
            except (ValueError, KeyError, IndexError):
                t_act = np.nan
            rows.append({"SessionKey": sk, "race": f"{ctx.circuit} {ctx.season}", "driver": a["Driver"], "pos": int(a["pos"]),
                         "neutralised": bool(ctx.wins), "pre": pick.label + str(pick.pit_laps),
                         "live": driven.label + str(driven.pit_laps), "actual": a["strategy"], "plan_changes": changes,
                         "react": d_re.label + str(d_re.pit_laps),
                         "regret_react": t_react - best.time, "regret_live_nolearn": t_nolearn - best.time,
                         "regret_live": t_live - best.time, "regret_actual": t_act - best.time})
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] {ctx.circuit} {ctx.season}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from . import config
    res = evaluate_learning()
    res.to_parquet(config.EVAL_DIR / "live_learning.parquet", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
        print(summarise_learning(res).round(4).to_string(index=False))
