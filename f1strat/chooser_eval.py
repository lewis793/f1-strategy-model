"""Rolling evaluation of the position-based chooser (:mod:`f1strat.chooser`).

Before each dry race since 2025, retrain on earlier races; for every finisher compare the
time-optimal pick with the position-based pick, both raced in a simulation of the *real*
field (actual rivals' strategies, race pace, lap-1 gaps, real safety cars, the race's own
tyre behaviour). ``--mode`` sets what the chooser itself may see:

    prerace     grid = qualifying order, pace = qualifying gap, rivals on their own
                time-optimal plans (what a team knows before the race)
    uncertain   prerace, averaged over rival plan / pit-lap / pace uncertainty
    real_plans  real lap-1 field, rivals' actual strategies, otherwise prerace
    real_pace   real lap-1 field, actual race pace, otherwise prerace
    real_tyres  real lap-1 field, the race's actual tyre behaviour, otherwise prerace
    perfect     everything real (upper bound; different random seed from the scoring)

    python -m f1strat.chooser_eval --mode prerace      # ~8 min

Result (2026-11-27, 40 races, 679 drivers; Δ places per driver, negative = better):
prerace +0.02, uncertain +0.07, real_plans +0.01, real_pace +0.02, real_tyres −0.06,
perfect −0.16. Choosing by position needs in-race information; see ROADMAP.md.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import config
from .chooser import choose_by_position, field_samples, prerace_field, rival_options
from .evaluate import ORACLE_PENALTY, clean_dry, quali_pace, react_plan, realised_time
from .fetch import finished_races
from .model import LapModel, load_compounds
from .position import OvertakeModel
from .racesim import Car, TyreGrid, compare_strategies, field_from_race
from .rolling import _ctx
from .safety import SCModel
from .strategy import Optimiser, RaceSetup
from .tyres import Inventory
from .weekend import CalibratedModel, fit_correction

MODES = ("prerace", "uncertain", "real_plans", "real_pace", "real_tyres", "perfect")


def run(mode: str = "prerace", start: str = "2025-01-01", limit: int = 999) -> pd.DataFrame:
    MODE = mode
    rows = []
    t0 = time.time()
    laps = pd.read_parquet(config.LAPS_PATH); pits = pd.read_parquet(config.PIT_STOPS_PATH); ev = pd.read_parquet(config.EVENTS_PATH)
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    compounds = load_compounds()
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    tests = [sk for sk, d in order.items() if d >= pd.Timestamp(start, tz="UTC")][:limit]
    for i, sk in enumerate(tests, 1):
        race = laps[laps.SessionKey == sk]
        if len(clean_dry(race)) < 200 or sk not in sessions: continue
        train = laps[dates < order[sk]]
        tp = pits[pits.SessionKey.isin(set(train.SessionKey))]
        sc = SCModel.fit(train, ev, tp)
        ctx = _ctx(sk, race, tp, ev, sc, sessions)
        if ctx is None: continue
        qp = quali_pace(sessions[sk])
        if len(qp) < 15: print("no quali", sk); continue
        model = LapModel(kind="hier").fit(train, compounds=compounds)
        overtake = OvertakeModel.fit(train, model)
        oracle = CalibratedModel(model, fit_correction(model, race, penalty=ORACLE_PENALTY))
        num2 = race.groupby("DriverNumber")[["Driver", "Team"]].first()
        # pre-race field: grid = qualifying order, pace = quali gap, own time-optimal plan
        setups, ranked, pre = {}, {}, []
        for num, gap in sorted(qp.items(), key=lambda kv: kv[1]):
            if num not in num2.index: continue
            drv, team = num2.loc[num, "Driver"], num2.loc[num, "Team"]
            inv = ctx.invs.get(int(num)) or Inventory.typical(True)
            setups[drv] = RaceSetup(ctx.circuit, ctx.season, ctx.total, ctx.pit_loss, track_temp=ctx.temp, inventory=inv, team=team)
            r = Optimiser(model, setups[drv]).optimise(sc_model=sc)
            if r.empty: continue
            ranked[drv] = r
            p = r.iloc[0]["plan"]
            pre.append({"name": drv, "pace": gap, "stints": p.stints, "ages": p.ages or [0] * len(p.stints), "team": team})
        field = prerace_field(pre, overtake)
        names = [c.name for c in field]
        tg = TyreGrid(model, ctx.circuit, ctx.season, ctx.total, ctx.temp)
        real = field_from_race(race, oracle, overtake)
        rnames = [c.name for c in real]
        otg = TyreGrid(oracle, ctx.circuit, ctx.season, ctx.total, ctx.temp)
        scen = {"windows": ctx.wins}
        for _, a in ctx.acts.iterrows():
            d = a["Driver"]
            if d not in names or d not in rnames or len(real) < 10: continue
            if MODE == "perfect":   # upper bound: real field, pace and tyres; SC still sampled (other seed)
                ch = choose_by_position(ranked[d], real, rnames.index(d), otg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                        sc_model=sc, seed=sk % 10_000 + 777)
            elif MODE in ("real_plans", "real_pace", "real_tyres"):
                # real field (actual lap-1 order/gaps), with exactly one ingredient left real:
                pre_by = {c.name: c for c in field}
                hyb = []
                for c in real:
                    pc = pre_by.get(c.name)
                    if pc is None:
                        hyb.append(c); continue
                    stints, ages = (c.stints, c.ages) if MODE == "real_plans" else (pc.stints, pc.ages)
                    pace = c.pace if MODE == "real_pace" else pc.pace
                    hyb.append(Car(c.name, pace, stints, ages, c.start_gap, c.team, c.corr))
                ch = choose_by_position(ranked[d], hyb, rnames.index(d), otg if MODE == "real_tyres" else tg, ctx.circuit,
                                        ctx.season, ctx.pit_loss, overtake, sc_model=sc, seed=sk % 10_000 + 777)
            elif MODE == "uncertain":
                fs = field_samples(field, names.index(d), {n: rival_options(ranked[n]) for n in ranked}, n=8, seed=sk)
                ch = choose_by_position(ranked[d], field, names.index(d), tg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                        sc_model=sc, seed=sk % 10_000, fields=fs)
            else:
                ch = choose_by_position(ranked[d], field, names.index(d), tg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                        sc_model=sc, seed=sk % 10_000)
            tp_, pp = ch["time_plan"], ch["plan"]
            row = {"sk": sk, "season": ctx.season, "circuit": ctx.circuit, "driver": d, "grid": names.index(d) + 1,
                   "pos": int(a["pos"]), "time_pick": tp_.label + str(tp_.pit_laps), "pos_pick": pp.label + str(pp.pit_laps),
                   "changed": pp.stints != tp_.stints, "pred_gain": ch.get("gain", 0.0)}
            if row["changed"]:
                o_opt = Optimiser(oracle, setups[d])
                best = o_opt.hindsight_best(scen)
                plans = {}
                for k, p in (("time", tp_), ("pos", pp)):
                    rp = react_plan(o_opt, p, ctx.wins)
                    plans[k] = (list(rp.stints), list(rp.ages))
                    if best is not None:
                        row[f"regret_{k}"] = realised_time(o_opt, p, ctx.wins) - best.time
                res = compare_strategies(real, rnames.index(d), plans, otg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                         sc_model=sc, events=ctx.ev_list, runs=200, seed=sk % 10_000).set_index("strategy")
                row["d_pos"] = float(res.loc["pos", "mean_pos"] - res.loc["time", "mean_pos"])
            else:
                row["d_pos"] = 0.0
            rows.append(row)
        r = pd.DataFrame(rows)
        print(f"[{time.time()-t0:4.0f}s] {i}/{len(tests)} {ctx.circuit} changed {r[r.sk==sk].changed.mean():.0%} "
              f"d_pos(changed) {r[(r.sk==sk)&r.changed].d_pos.mean():+.2f}", flush=True)
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame, n: int = 4000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    per = r.groupby("sk")["d_pos"].mean().to_numpy()
    bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
    c = r[r["changed"]]
    return {"drivers": len(r), "changed": float(r["changed"].mean()), "d_pos": float(r["d_pos"].mean()),
            "d_pos_lo": float(np.percentile(bs, 5)), "d_pos_hi": float(np.percentile(bs, 95)),
            "predicted_gain": float(c["pred_gain"].mean()) if len(c) else 0.0,
            "corr_pred_real": float(np.corrcoef(c["pred_gain"], -c["d_pos"])[0, 1]) if len(c) > 2 else float("nan")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="prerace")
    ap.add_argument("--start", default="2025-01-01")
    a = ap.parse_args()
    res = run(a.mode, a.start)
    out = config.EVAL_DIR / "rolling" / f"position_{a.mode}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    print(summarise(res))
