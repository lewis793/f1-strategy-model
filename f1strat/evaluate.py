"""Model evaluation on held-out races.

The split is by whole race and by time: the most recent N races are the test set, so
the model never sees laps from a race it is scored on.

Three questions, from least to most model-dependent:

1. **Does the tyre model explain real race times?** (``cost_check``) For each driver,
   sum their actual lap times over the race's green laps and remove car/driver pace
   using their qualifying gap to pole. What is left is mostly strategy (compound
   choice, tyre ages, stops) plus noise. The model predicts that strategy cost from
   the laps each driver actually ran. Nothing here is fitted on the test race, so a
   model that explains more of the variance than "stops x pit loss" is learning
   something real.

2. **How much time does each strategy chooser lose?** (``regret``) For the winner's
   tyre inventory, each chooser picks a plan before the race. The plan is raced
   through the race's *own* tyre behaviour (the "oracle": the model refitted on the
   race's laps) and the neutralisations that actually happened, re-planning once
   the first one appears, as a team would. Regret is the time lost against the best
   strategy with full hindsight. The oracle shares the model's structure, so this
   flatters the model somewhat.

2b. **Positions in a simulated race** (``sim``). The time yardstick above ignores
   track position: it says winners lose ~14 s to their own strategy, which is not
   believable. Here the whole field is simulated (:mod:`f1strat.racesim`) with each
   car's real strategy, its pace on the day, the gaps after lap 1, the neutralisations
   that happened and the overtaking model (fitted on training races only). Then one
   top-5 driver's strategy is swapped for each chooser's pick (re-planned at the first
   neutralisation) and the change in that driver's finishing position is measured with
   common random numbers. Negative = the pick would have gained places. The simulation
   with everyone on their real strategies is first checked against the real result
   (``sim_check``).

3. **Does it agree with what winners ran?** Compound sequence, stop count and start
   compound, versus the winner and the top 5. Noisy (winners win on pace, and their
   strategies react to incidents) but it is the most direct sanity check.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import openf1
from .config import DRY_COMPOUNDS
from .fetch import finished_races
from .model import GROUP, HIER_PENALTY, LapModel
from .safety import SCModel, events_table
from .strategy import ABBR, Optimiser, RaceSetup, Strategy
from .tyres import Inventory, driver_inventories, inventory_check, weekend_sessions
from .weekend import CalibratedModel, fit_correction, fit_practice_wear, weekend_practice

SIM_RUNS = 120
SIM_DRIVERS = 5          # top-N finishers whose strategy is swapped in the simulation


def split_by_race(laps: pd.DataFrame, n_test: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    order = laps.groupby("SessionKey")["RaceDate"].first().sort_values()
    test_keys = set(order.index[-n_test:])
    is_test = laps["SessionKey"].isin(test_keys)
    return laps[~is_test], laps[is_test]


def clean_dry(laps: pd.DataFrame) -> pd.DataFrame:
    return laps[laps["IsClean"] & laps["Compound"].isin(DRY_COMPOUNDS)].copy()


def residuals(model, race: pd.DataFrame) -> pd.DataFrame:
    df = clean_dry(race)
    df["f"] = model.predict_delta(df) if model is not None else 0.0
    b = (df["LapTimeFC"] - df["f"]).groupby([df[g] for g in GROUP]).transform("median")
    df["resid"] = df["LapTimeFC"] - b - df["f"]
    return df


def metrics(scored: pd.DataFrame) -> dict:
    grp_mean = scored.groupby(GROUP)["LapTimeFC"].transform("mean")
    sst = float(((scored["LapTimeFC"] - grp_mean) ** 2).sum())
    r = scored["resid"]
    return {"laps": len(scored), "MAE": float(r.abs().mean()), "RMSE": float(np.sqrt((r ** 2).mean())),
            "R2_within": 1 - float((r ** 2).sum()) / sst}


def actual_strategies(race: pd.DataFrame) -> pd.DataFrame:
    """Compound sequence, pit laps, stint lengths and set ages per driver who
    completed >=90% of the race."""
    out = []
    n = race["TotalLaps"].iloc[0]
    for drv, g in race.sort_values("LapNumber").groupby("Driver"):
        if g["LapNumber"].max() < 0.9 * n or g["Compound"].isna().all():
            continue
        st = g.dropna(subset=["Stint"]).groupby("Stint").agg(
            c=("Compound", "first"), start=("LapNumber", "min"), end=("LapNumber", "max"),
            age=("TyreAgeAtStart", "first"))
        seq = "-".join(ABBR.get(c, "?") for c in st["c"])
        out.append({"Driver": drv, "DriverNumber": int(g["DriverNumber"].iloc[0]), "strategy": seq,
                    "pit_laps": st["end"].tolist()[:-1],
                    "stints": list(zip(st["c"], (st["end"] - st["start"] + 1).astype(int))),
                    "ages": st["age"].fillna(0).astype(int).tolist(), "last_lap": int(g["LapNumber"].max())})
    return pd.DataFrame(out)


def pit_loss_lookup(pit_losses: pd.DataFrame, circuit: str, season: int | None = None) -> float:
    if pit_losses is None or pit_losses.empty:
        return 22.0
    sub = pit_losses[pit_losses["Circuit"] == circuit]
    if season is not None and (sub["Season"] == season).sum() >= 5:
        sub = sub[sub["Season"] == season]
    if len(sub) >= 5:
        return float(sub["PitLoss"].median())
    return float(pit_losses["PitLoss"].median())


# Light shrinkage: the oracle should follow what the race actually showed.
ORACLE_PENALTY = {**HIER_PENALTY, "r_off": 20.0, "r_deg": 20.0}


def tyre_errors(model, race: pd.DataFrame) -> dict:
    """The model's tyre error for this race (compound gaps vs medium in s, slopes in s/lap):
    a lightly regularised correction fitted on the race's own laps *is* the error."""
    corr = fit_correction(model, race, penalty=ORACLE_PENALTY)
    out = {}
    for c in DRY_COMPOUNDS:
        if corr.n_laps.get(c, 0) >= 100:
            out[f"deg_err_{c[0]}"] = corr.slope[c] / 10.0
    for c in ("SOFT", "HARD"):
        if corr.n_laps.get(c, 0) >= 100 and corr.n_laps.get("MEDIUM", 0) >= 100:
            out[f"gap_err_{c[0]}M"] = corr.off[c] - corr.off["MEDIUM"]
    return out


# --------------------------------------------------------------------------- data for checks

def race_result(session_key: int) -> dict[int, int]:
    """driver number -> classified position."""
    res = openf1.cached_get("session_result", {"session_key": session_key}, f"result_{session_key}")
    return {int(r["driver_number"]): int(r["position"]) for r in res if r.get("position")}


def quali_pace(race_session: dict) -> dict[int, float]:
    """driver number -> best qualifying lap minus pole (s)."""
    q = [s for s in weekend_sessions(race_session) if s["session_name"] == "Qualifying"]
    if not q:
        return {}
    laps = pd.DataFrame(openf1.cached_get("laps", {"session_key": q[0]["session_key"]}, str(q[0]["session_key"])))
    if laps.empty:
        return {}
    best = laps.dropna(subset=["lap_duration"]).groupby("driver_number")["lap_duration"].min()
    pole = best.min()
    best = best[best <= 1.07 * pole]           # drivers without a representative lap are dropped
    return {int(k): float(v - pole) for k, v in best.items()}


def realised_windows(events: pd.DataFrame, session_key, sc: SCModel) -> list[tuple[int, int, float]]:
    ev = events[events["SessionKey"] == session_key]
    return [(int(e.start), int(e.end), sc.pit_factor.get(e.kind, 0.5)) for e in ev.itertuples(index=False)]


def realise_ages(plan: Strategy, inv: Inventory) -> Strategy:
    """Give a plan the sets the driver actually has (freshest first, in order of use)."""
    left = {c: inv.ages(c) for c in DRY_COMPOUNDS}
    ages = []
    for c, _, _ in plan.stints:
        ages.append(left[c].pop(0) if left[c] else 0)
    return Strategy(plan.stints, plan.time, ages)


def realised_time(opt: Optimiser, plan: Strategy, windows) -> float:
    """Time of ``plan`` in the realised race: the team re-plans at each neutralisation in
    turn, knowing only that one (not the ones still to come), and the resulting strategy is
    timed with all of them. (Re-planning once with every window known, as before 2026-11-28,
    let the plan time later stops to neutralisations nobody could foresee.)"""
    wins = sorted(tuple(w) for w in windows)
    p = react_plan(opt, plan, wins)
    return float(opt.evaluate(p.lengths, p.ages, {"windows": wins}).time)


def react_plan(opt: Optimiser, plan: Strategy, windows) -> Strategy:
    """The strategy actually driven when the team re-plans at each neutralisation in turn,
    knowing only that one."""
    p = plan
    for w in sorted(tuple(w) for w in windows):
        p = opt.replan(p, {"windows": [w]})
    return p


# --------------------------------------------------------------------------- 1. cost check

def cost_check(race: pd.DataFrame, qpace: dict[int, float], models: dict, pit_loss: float) -> pd.DataFrame:
    """Per driver: pace-adjusted green-lap time vs each model's predicted strategy cost."""
    n = int(race["TotalLaps"].iloc[0])
    neutral = race.groupby("LapNumber")["IsNeutralised"].any()
    wet = race[race["Compound"].isin(["INTERMEDIATE", "WET"])]["LapNumber"].unique()
    green = [l for l in range(2, n - 1) if not neutral.get(l, True) and l not in wet]
    rows = []
    for drv, g in race.groupby("DriverNumber"):
        g = g.set_index("LapNumber")
        if int(drv) not in qpace or g.index.max() < n - 2:
            continue
        g = g.reindex(green)
        g.index.name = "LapNumber"
        if g["LapTime"].isna().sum() > 2 or g["Compound"].isna().any() or not g["Compound"].isin(DRY_COMPOUNDS).all():
            continue
        lt = g["LapTime"].fillna(g["LapTime"].median())
        row = {"DriverNumber": int(drv), "Driver": g["Driver"].dropna().iloc[0],
               "Team": g["Team"].dropna().iloc[0] if g["Team"].notna().any() else None,
               "y": float(lt.sum()), "q": qpace[int(drv)], "laps": len(green),
               "stops": int(g["IsPitInLap"].fillna(False).sum())}
        df = g.reset_index()
        for name, m in models.items():
            row[f"m_{name}"] = float(np.sum(m.predict_delta(df))) + pit_loss * row["stops"]
        row["m_stops"] = pit_loss * row["stops"]
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["r"] = out["y"] - out["laps"] * out["q"]        # pace-adjusted
    # drop gross outliers (damage, penalties served in the pits, a bad quali lap)
    dev = (out["r"] - out["r"].median()).abs()
    mad = dev.median()
    return out[dev <= 4 * 1.4826 * mad] if mad > 0 else out


def cost_check_summary(cc: pd.DataFrame) -> pd.DataFrame:
    """How much of the pace-adjusted time differences each predicted strategy cost
    explains: median per-race correlation, pooled variance explained (each race
    demeaned), and teammate sign accuracy (pairs whose predicted costs differ >=3 s)."""
    cc = cc.copy()
    cc["r"] = cc["r"] - cc.groupby("SessionKey")["r"].transform("mean")
    rows = {}
    for col in [c for c in cc.columns if c.startswith("m_")]:
        m = cc[col] - cc.groupby("SessionKey")[col].transform("mean")
        per_race = [np.corrcoef(g["r"], m[g.index])[0, 1] for _, g in cc.groupby("SessionKey")
                    if len(g) >= 8 and m[g.index].std() > 0]
        hits = tot = 0
        for _, t in cc.assign(m=m).groupby(["SessionKey", "Team"]):
            if len(t) != 2:
                continue
            dm = t["m"].iloc[0] - t["m"].iloc[1]
            dr = t["r"].iloc[0] - t["r"].iloc[1]
            if abs(dm) >= 3:
                tot += 1
                hits += np.sign(dm) == np.sign(dr)
        rows[col[2:]] = {"drivers": len(cc), "median_race_corr": float(np.median(per_race)) if per_race else np.nan,
                         "races_corr_pos": f"{sum(c > 0 for c in per_race)}/{len(per_race)}",
                         "var_explained": 1 - float((cc["r"] - m).var() / cc["r"].var()),
                         "teammate_sign_acc": hits / tot if tot else np.nan, "teammate_pairs": tot}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- run

def run(laps: pd.DataFrame, pit_losses: pd.DataFrame, n_test: int = 16, use_practice: bool = True,
        verbose: bool = True, extra: pd.DataFrame | None = None, compounds: dict | None = None) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    train, test = split_by_race(laps, n_test)
    pits_train = pit_losses[~pit_losses["SessionKey"].isin(test["SessionKey"].unique())]
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    events = events_table(laps)
    sc = SCModel.fit(train, events, pits_train)
    if verbose:
        print(f"train races={train['SessionKey'].nunique()} clean laps={len(clean_dry(train)):,}  |  "
              f"test races={test['SessionKey'].nunique()} clean laps={len(clean_dry(test)):,}")
        print(f"SC model: pit cost factor {sc.pit_factor}, durations {sc.duration}")
        print("fitting hier ...", flush=True)
    if extra is not None and len(extra):
        extra = extra[~extra["Weekend"].isin(set(test["SessionKey"]))]     # no test-weekend data
        if verbose:
            print(f"extra training laps (train weekends only): {len(extra):,}")
    from .config import MODEL_TERMS
    hier = LapModel(kind="hier", terms=MODEL_TERMS).fit(train, extra=extra, compounds=compounds)
    from .position import OvertakeModel
    overtake = OvertakeModel.fit(train, hier)

    scored = {k: [] for k in ("intercept_only", "hier", "hier+fp", "hier+oracle")}
    tyre_rows, regret_rows, agree_rows, cc_frames, inv_frames = [], [], [], [], []
    sim_rows, sim_check_rows = [], []
    for sk, race in test.groupby("SessionKey"):
        circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
        if len(clean_dry(race)) < 200:
            if verbose:
                print(f"  skip {season} {circuit}: too few clean dry laps (wet race?)")
            continue
        if verbose:
            print(f"  {season} {circuit}", flush=True)
        sess = sessions[sk]
        total = int(race["TotalLaps"].iloc[0])
        fp = weekend_practice(sess, total) if use_practice else pd.DataFrame()
        hier_fp = CalibratedModel(hier, fit_practice_wear(hier, fp)) if len(fp) else hier
        oracle = CalibratedModel(hier, fit_correction(hier, race, penalty=ORACLE_PENALTY))

        # lap-time accuracy and tyre-parameter error
        scored["intercept_only"].append(residuals(None, race))
        for name, m in (("hier", hier), ("hier+fp", hier_fp), ("hier+oracle", oracle)):
            scored[name].append(residuals(m, race))
        for name, m in (("hier", hier), ("hier+fp", hier_fp)):
            tyre_rows.append({"variant": name, "Circuit": circuit, "Season": season, **tyre_errors(m, race)})

        pl = pit_loss_lookup(pits_train, circuit)
        temp = float(race["TrackTemp"].median())

        # 1. cost check against real drivers
        cc = cost_check(race, quali_pace(sess), {"hier": hier, "hier+fp": hier_fp, "oracle": oracle}, pl)
        if not cc.empty:
            cc_frames.append(cc.assign(SessionKey=sk, Circuit=circuit))

        # inventories
        invs = driver_inventories(sess)
        ic = inventory_check(race, invs)
        if not ic.empty:
            inv_frames.append(ic.assign(Circuit=circuit))
        result = race_result(sk)
        acts = actual_strategies(race)
        acts["pos"] = acts["DriverNumber"].map(result)
        acts = acts.dropna(subset=["pos"]).sort_values("pos")
        if acts.empty:
            continue
        win = acts.iloc[0]
        inv = invs.get(int(win["DriverNumber"]), Inventory.typical(True))

        # 2. choosers and regret under the realised race
        wins = realised_windows(events, sk, sc)
        o_opt = Optimiser(oracle, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
        best = o_opt.hindsight_best({"windows": wins})
        picks = {
            "old (new tyres, green)": realise_ages(
                Optimiser(hier, RaceSetup(circuit, season, total, pl, track_temp=temp)).optimise().iloc[0]["plan"], inv),
            "+tyre sets": Optimiser(hier, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
            .optimise().iloc[0]["plan"],
        }
        opt_full = Optimiser(hier, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
        picks["+tyre sets +SC"] = opt_full.optimise(sc_model=sc).iloc[0]["plan"]
        if len(fp):
            opt_fp = Optimiser(hier_fp, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
            picks["+tyre sets +SC +practice"] = opt_fp.optimise(sc_model=sc).iloc[0]["plan"]
        mh = round(total * 0.4)
        picks["naive M-H at 40%"] = realise_ages(Strategy([("MEDIUM", 1, mh), ("HARD", mh + 1, total)], 0.0), inv)

        row = {"Season": season, "Circuit": circuit, "events": len(wins),
               "hindsight_best": f"{best.label} {best.pit_laps}" if best else None,
               "winner": f"{win['strategy']} {win['pit_laps']}"}
        for name, plan in picks.items():
            row[f"{name}|pick"] = f"{plan.label} {plan.pit_laps}"
            row[f"{name}|regret"] = realised_time(o_opt, plan, wins) - best.time if best else np.nan
        if "?" not in win["strategy"] and all(c in o_opt.grid for c, _ in win["stints"]) \
                and win["last_lap"] == total:
            try:
                row["winner actual|regret"] = o_opt.evaluate(win["stints"], win["ages"],
                                                             {"windows": wins}).time - best.time
            except (ValueError, KeyError, IndexError):
                pass
        regret_rows.append(row)

        # 2b. positions in a simulated race (track position)
        try:
            rows_r, check = _sim_yardstick(race, sk, oracle, hier, sc, overtake, acts, invs, wins, events,
                                           pl, temp, picks["+tyre sets +SC"])
            sim_rows += rows_r
            if check:
                sim_check_rows.append({"Season": season, "Circuit": circuit, **check})
        except Exception as e:      # noqa: BLE001 - the yardstick must not stop the evaluation
            if verbose:
                print(f"    sim skipped: {e!r}")

        # 3. agreement with the winner / top 5
        top5 = set(acts.head(5)["strategy"])
        for name, plan in picks.items():
            if name.startswith("naive"):
                continue
            agree_rows.append({
                "chooser": name, "Circuit": circuit,
                "same_sequence_as_winner": plan.name == win["strategy"],
                "same_stops_as_winner": plan.stops == win["strategy"].count("-"),
                "same_start_compound": plan.name[0] == win["strategy"][0],
                "sequence_in_top5": plan.name in top5})

    # ------------------------------------------------------------------ summaries
    scored = {k: pd.concat(v, ignore_index=True) for k, v in scored.items() if v}
    table = pd.DataFrame({k: metrics(v) for k, v in scored.items()}).T
    tyre = pd.DataFrame(tyre_rows)
    tyre_summary = tyre.drop(columns=["Circuit", "Season"]).groupby("variant").agg(lambda x: x.abs().mean())
    cc = pd.concat(cc_frames, ignore_index=True) if cc_frames else pd.DataFrame()
    cc_summary = cost_check_summary(cc) if not cc.empty else pd.DataFrame()
    regrets = pd.DataFrame(regret_rows)
    rcols = [c for c in regrets.columns if c.endswith("|regret")]
    regret_summary = regrets[rcols].agg(["mean", "median", "max"]).T
    regret_summary["within_5s"] = (regrets[rcols] <= 5).sum()
    regret_summary["races"] = regrets[rcols].notna().sum()
    regret_summary.index = [c.split("|")[0] for c in regret_summary.index]
    agree = pd.DataFrame(agree_rows)
    agree_summary = agree.drop(columns="Circuit").groupby("chooser", sort=False).agg(["sum", "count"])
    agree_summary = agree_summary.xs("sum", axis=1, level=1).astype(int).astype(str) + "/" + \
        agree_summary.xs("count", axis=1, level=1).astype(str)
    sim = pd.DataFrame(sim_rows)
    sim_check = pd.DataFrame(sim_check_rows)
    sim_summary = _sim_summary(sim)
    invc = pd.concat(inv_frames, ignore_index=True) if inv_frames else pd.DataFrame()
    inv_rate = float(invc["explained"].mean()) if not invc.empty else np.nan

    if verbose:
        f2 = lambda x: f"{x:.2f}"  # noqa: E731
        with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 30):
            print("\n== Held-out lap-time accuracy (within driver-race) ==")
            print(table.to_string(float_format=lambda x: f"{x:.4f}"))
            print("\n== Tyre model error, mean |error| over test races ==")
            print(tyre_summary.to_string(float_format=lambda x: f"{x:.3f}"))
            print(f"\n== Tyre inventory reconstruction: {inv_rate:.0%} of race stints explained "
                  f"({len(invc)} stints) ==")
            print("\n== 1. Real drivers: pace-adjusted green-lap time vs predicted strategy cost ==")
            print(cc_summary.to_string(float_format=f2))
            print("\n== 2. Regret in the realised race (s lost vs hindsight-best, winner's tyre sets) ==")
            print(regret_summary.to_string(float_format=lambda x: f"{x:.1f}"))
            if not sim_summary.empty:
                print(f"\n== 2b. Simulated race: finishing-position change vs the real strategy "
                      f"(top-{SIM_DRIVERS} drivers, negative = gains places) ==")
                print(sim_summary.to_string(float_format=lambda x: f"{x:.2f}"))
                print(f"   check (real strategies -> real result): median Spearman "
                      f"{sim_check['spearman'].median():.2f}, mean |position error| "
                      f"{sim_check['mae'].mean():.2f}, simulated passes/race {sim_check['passes'].mean():.0f}")
            print("\n== 3. Agreement with the winner / top 5 ==")
            print(agree_summary.to_string())
            print()
            show = regrets[["Season", "Circuit", "events", "hindsight_best", "winner"]
                           + [c for c in regrets.columns if c.startswith("+tyre sets +SC|")
                              or c.startswith("old")]]
            print(show.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return {"table": table, "tyre": tyre, "tyre_summary": tyre_summary, "cost_check": cc,
            "cost_check_summary": cc_summary, "regrets": regrets, "regret_summary": regret_summary,
            "agreement": agree, "agreement_summary": agree_summary, "inventory_check": invc,
            "inventory_rate": inv_rate, "sc_model": sc, "model": hier, "scored": scored,
            "sim": sim, "sim_check": sim_check, "sim_summary": sim_summary, "overtake": overtake}


# --------------------------------------------------------------------------- persistence

SAVED_TABLES = ("table", "tyre_summary", "cost_check", "cost_check_summary", "regrets",
                "regret_summary", "agreement", "agreement_summary", "inventory_check",
                "sim", "sim_check", "sim_summary")


# --------------------------------------------------------------------------- 2b. simulated race

def _sim_yardstick(race, sk, oracle, hier, sc, overtake, acts, invs, wins, events, pit_loss, temp,
                   winner_pick) -> tuple[list[dict], dict]:
    from scipy.stats import spearmanr

    from .racesim import TyreGrid, compare_strategies, field_from_race, field_positions
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    total = int(race["TotalLaps"].iloc[0])
    cars = field_from_race(race, oracle, overtake)
    if len(cars) < 10:
        return [], {}
    tg = TyreGrid(oracle, circuit, season, total, temp)
    ev = events[events["SessionKey"] == sk]
    ev_list = [(int(e.start), int(e.end), e.kind) for e in ev.itertuples(index=False)]
    kw = dict(sc_model=sc, events=ev_list, runs=SIM_RUNS, seed=int(sk) % 10_000)

    mp, passes = field_positions(cars, tg, circuit, season, pit_loss, overtake, **kw)
    pos_real = acts.set_index("Driver")["pos"]
    names = [c.name for c in cars]
    real = np.array([pos_real.get(n, np.nan) for n in names], float)
    ok = np.isfinite(real)
    check = {"cars": len(cars), "spearman": float(spearmanr(mp[ok], real[ok]).correlation),
             "mae": float(np.mean(np.abs(mp[ok] - pd.Series(real[ok]).rank().to_numpy()))),
             "passes": passes}

    rows = []
    scen = {"windows": wins}
    order = list(acts.sort_values("pos")["Driver"])
    num = acts.set_index("Driver")["DriverNumber"]
    for d in order[:SIM_DRIVERS]:
        if d not in names:
            continue
        idx = names.index(d)
        inv = invs.get(int(num[d]), Inventory.typical(True))
        o_opt = Optimiser(oracle, RaceSetup(circuit, season, total, pit_loss, track_temp=temp, inventory=inv))
        if d == order[0]:
            model_pick = winner_pick
        else:
            model_pick = Optimiser(hier, RaceSetup(circuit, season, total, pit_loss, track_temp=temp,
                                                   inventory=inv)).optimise(sc_model=sc).iloc[0]["plan"]
        mh = round(total * 0.4)
        naive = realise_ages(Strategy([("MEDIUM", 1, mh), ("HARD", mh + 1, total)], 0.0), inv)
        plans = {"actual": (cars[idx].stints, cars[idx].ages)}
        for name, plan in (("+tyre sets +SC", model_pick), ("naive M-H at 40%", naive)):
            try:
                rp = react_plan(o_opt, plan, scen["windows"])
            except (StopIteration, KeyError, IndexError, ValueError):
                continue
            plans[name] = (list(rp.stints), list(rp.ages))
        hb = o_opt.hindsight_best(scen)
        if hb is not None:
            plans["time-hindsight best"] = (list(hb.stints), list(hb.ages))
        res = compare_strategies(cars, idx, plans, tg, circuit, season, pit_loss, overtake, **kw).set_index("strategy")
        a = res.loc["actual"]
        for name in res.index:
            rows.append({"Season": season, "Circuit": circuit, "Driver": d, "real_pos": int(pos_real.get(d)),
                         "chooser": name, "plan": res.loc[name, "label"],
                         "mean_pos": float(res.loc[name, "mean_pos"]),
                         "d_pos": float(res.loc[name, "mean_pos"] - a["mean_pos"]),
                         "d_time": float(res.loc[name, "time"] - a["time"])})
    return rows, check


def _sim_summary(sim: pd.DataFrame) -> pd.DataFrame:
    if sim.empty:
        return pd.DataFrame()
    s = sim[sim["chooser"] != "actual"]
    return s.groupby("chooser", sort=False).agg(
        cases=("d_pos", "size"), mean_d_pos=("d_pos", "mean"), median_d_pos=("d_pos", "median"),
        gains_half_place=("d_pos", lambda x: (x < -0.5).mean()),
        loses_half_place=("d_pos", lambda x: (x > 0.5).mean()),
        mean_d_time=("d_time", "mean"))


def save_results(res: dict, out_dir) -> None:
    """Write the evaluation tables (for the interface) as parquet + a small json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in SAVED_TABLES:
        df = res.get(k)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.copy()
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].astype(str)
            df.columns = [str(c) for c in df.columns]
            df.index = df.index.astype(str)
            df.rename_axis("index").reset_index().to_parquet(out / f"{k}.parquet")
    (out / "meta.json").write_text(json.dumps({"inventory_rate": res.get("inventory_rate"),
                                               "sc_pit_factor": res["sc_model"].pit_factor}), encoding="utf-8")


def load_results(out_dir) -> dict:
    out = Path(out_dir)
    if not (out / "meta.json").exists():
        return {}
    res = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in SAVED_TABLES:
        f = out / f"{k}.parquet"
        if f.exists():
            df = pd.read_parquet(f).set_index("index")
            for c in df.columns:
                num = pd.to_numeric(df[c].replace({"nan": None, "None": None}), errors="coerce")
                if num.notna().sum() == df[c].replace({"nan": None, "None": None}).notna().sum():
                    df[c] = num
            res[k] = df
    return res
