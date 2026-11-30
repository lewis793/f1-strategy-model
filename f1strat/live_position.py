"""Live races, step 3: choosing by finishing position during the race.

Before the race, choosing a strategy by simulated finishing position instead of race time
doesn't help (:mod:`f1strat.chooser_eval`, prerace +0.02 places): nobody knows the rivals'
plans or pace well enough. With full information it gains 0.16 places. During a race part of
that information is real: the gaps on track, every rival's tyres and stops so far, the pace
each car has shown, and how the tyres behave today. This module re-chooses by position at a
lap ``k`` using only what is known at the end of lap ``k``:

* the field: each car's real gap to the leader at the end of lap ``k``;
* each rival's stints so far (compound, age); its future = its own time-optimal remainder
  from that state (``Optimiser.live_options``), or (``uncertain``) one of its top
  remainders with its future stops jittered;
* pace: each car's race pace on laps 1..k (``racesim.race_paces``);
* tyres: the practice-calibrated model + in-race correction on laps 1..k
  (``live.in_race_correction``);
* safety cars: sampled after lap ``k`` (the simulator starts at the end of lap ``k``).

The focus car's candidates are its live options at lap ``k + 1`` (ranked by expected time);
the time pick is the first, the position pick the best by simulated finishing position
(:func:`f1strat.chooser.choose_by_position`). Both are then raced in the *real* rest of the
race: rivals on their actual strategies with their actual race pace, the race's own tyre
behaviour, the real neutralisations after lap ``k`` (the focus car reacts to each knowing
only that one), from the real gaps at lap ``k``.

    python -m f1strat.live_position --mode uncertain     # ~20-40 min

Result (2026-11-30, ``uncertain``, 40 races 2025-26, 1,970 choices at 25/45/65% distance):
the position pick differs from the time pick in 4.8% of choices; Δ finishing position per
choice -0.002 (90% race-bootstrap -0.014 … +0.009); when it differs -0.05 places for +2.1 s,
against a predicted gain of 0.44 places (over-confident ×9). ``known`` (rivals on their single
best remainder, stopped at 21 races for memory): changed 8%, -0.005 per choice, -0.07 when
changed. In-race information doesn't make choosing by position pay: the gain with full
information (-0.16, ``chooser_eval --mode perfect``) comes from knowing rivals' *future*
stops and pace, which the race so far doesn't reveal. Keep the time pick live; show the
position view as information.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .chooser import choose_by_position
from .config import DRY_COMPOUNDS
from .evaluate import ORACLE_PENALTY, clean_dry, react_plan
from .live import in_race_correction
from .racesim import Car, TyreGrid, compare_strategies, field_from_race, race_paces
from .strategy import Optimiser, RaceSetup, Strategy
from .tyres import Inventory
from .weekend import CalibratedModel, fit_correction, fit_practice_wear

FRACTIONS = (0.25, 0.45, 0.65)   # decision points (share of race distance)
MODES = ("known", "uncertain")
RIVAL_TOP = 4                    # uncertain: rival remainders sampled from its top-k
RIVAL_TEMP = 3.0                 # ... weighted exp(-gap / temp)
JITTER = 3                       # ... future stops moved by up to this many laps
N_FIELDS = 6                     # ... versions of the field averaged over


# --------------------------------------------------------------------------- race state at lap k

def driven_at(d: pd.DataFrame, k: int, total: int) -> Strategy | None:
    """One driver's race so far as a Strategy: stints up to lap ``k``, the current one open to
    the end. A stop at the end of lap ``k`` is already committed (the next stint is known)."""
    x = d[d["LapNumber"] <= k + 1].sort_values("LapNumber")
    if x.empty or x["LapNumber"].max() < k:
        return None
    stints, ages = [], []
    for _, g in x.groupby("Stint", sort=True):
        c = g["Compound"].iloc[0]
        if c not in DRY_COMPOUNDS:
            return None
        s, e = int(g["LapNumber"].min()), int(g["LapNumber"].max())
        if s > k + 1:
            continue
        if s == k + 1 and not bool(x.loc[x["LapNumber"] == k, "IsPitInLap"].fillna(False).any()):
            continue
        a = g["TyreAgeAtStart"].iloc[0]
        stints.append([c, s, e])
        ages.append(int(a) if pd.notna(a) else 0)
    if not stints or stints[0][1] != 1:
        return None
    for i in range(1, len(stints)):                 # missing laps in the timing: close the gaps
        stints[i][1] = stints[i - 1][2] + 1
        if stints[i][1] > stints[i][2] and i < len(stints) - 1:
            return None
    stints[-1][2] = total
    return Strategy([tuple(s) for s in stints], 0.0, ages)


def gaps_at(race: pd.DataFrame, k: int) -> pd.Series:
    """Driver -> gap to the leader at the end of lap ``k`` (start time of lap ``k + 1``)."""
    nxt = race[race["LapNumber"] == k + 1].set_index("Driver")
    t = pd.to_datetime(nxt["date_start"], utc=True, errors="coerce")
    g = (t - t.min()).dt.total_seconds()
    if g.notna().sum() < 10:                        # fall back to the timing gap
        g = pd.to_numeric(race[race["LapNumber"] == k].set_index("Driver")["GapToLeader"], errors="coerce").fillna(0.0)
    return g.dropna()


def running_at(windows: list, k: int) -> bool:
    return any(w[0] <= k + 1 and w[1] >= k for w in windows)


def _as_ranked(opts: pd.DataFrame) -> pd.DataFrame:
    """live_options rows in the shape the chooser expects."""
    r = opts.copy()
    r["time"] = r["gap"].astype(float)
    r["pit_laps"] = [p.pit_laps for p in r["plan"]]
    return r


def _jitter_future(stints, ages, k: int, rng) -> tuple[list, list]:
    st = [list(x) for x in stints]
    for i in range(len(st) - 1):
        if st[i][2] <= k:                            # history
            continue
        lo = max(st[i][1] + 2, k + 1) - st[i][2]
        hi = st[i + 1][2] - 2 - st[i][2]
        if lo > hi:
            continue
        dlt = int(np.clip(rng.integers(-JITTER, JITTER + 1), lo, hi))
        st[i][2] += dlt
        st[i + 1][1] += dlt
    return [tuple(x) for x in st], list(ages)


# --------------------------------------------------------------------------- evaluation

def evaluate(mode: str = "uncertain", start: str = "2025-01-01", limit: int | None = None,
             fractions=FRACTIONS, verbose: bool = True) -> pd.DataFrame:
    from . import config
    from .fetch import finished_races
    from .model import LapModel, load_compounds
    from .position import OvertakeModel
    from .rolling import _ctx
    from .safety import SCModel
    laps = pd.read_parquet(config.LAPS_PATH)
    pits = pd.read_parquet(config.PIT_STOPS_PATH)
    ev = pd.read_parquet(config.EVENTS_PATH)
    extra = pd.read_parquet(config.EXTRA_LAPS_PATH) if config.EXTRA_LAPS_PATH.exists() else pd.DataFrame()
    prac = extra[extra["SessionName"].fillna("").str.startswith("Practice")] if len(extra) else extra
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    comp = load_compounds()
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    tests = [sk for sk, d in order.items() if d >= pd.Timestamp(start, tz="UTC")][:limit]
    rows, t0 = [], time.time()
    for ti, sk in enumerate(tests, 1):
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
        overtake = OvertakeModel.fit(train, model)
        fp = prac[prac["Weekend"] == sk] if len(prac) else prac
        base = CalibratedModel(model, fit_practice_wear(model, fp)) if len(fp) else model
        oracle = CalibratedModel(model, fit_correction(model, race, penalty=ORACLE_PENALTY))
        otg = TyreGrid(oracle, ctx.circuit, ctx.season, ctx.total, ctx.temp)
        real_full = {c.name: c for c in field_from_race(race, oracle, overtake)}
        num = race.groupby("Driver")["DriverNumber"].first()
        team = race.groupby("Driver")["Team"].first()
        N = ctx.total
        rng = np.random.default_rng(int(sk) % 100_000)
        for frac in fractions:
            k = int(round(frac * N))
            if running_at(ctx.wins, k):
                continue
            gaps = gaps_at(race, k)
            mk = in_race_correction(base, race, k)
            tg = TyreGrid(mk, ctx.circuit, ctx.season, N, ctx.temp)
            pace = race_paces(race[race["LapNumber"] <= k], mk)
            # every car's state and live options at lap k (what the pit wall can compute)
            state, ranked, setups = {}, {}, {}
            for d in real_full:
                if d not in gaps.index or d not in pace.index:
                    continue
                dr = driven_at(race[race["Driver"] == d], k, N)
                if dr is None:
                    continue
                inv = ctx.invs.get(int(num[d])) or Inventory.typical(True)
                setups[d] = RaceSetup(ctx.circuit, ctx.season, N, ctx.pit_loss, track_temp=ctx.temp, inventory=inv,
                                      team=team.get(d))
                try:
                    opts = Optimiser(mk, setups[d]).live_options(dr, k + 1, sc_model=sc)
                except (ValueError, KeyError, IndexError, RuntimeError):
                    opts = pd.DataFrame()
                state[d] = dr
                if len(opts):
                    ranked[d] = _as_ranked(opts)
            names = [d for d in sorted(state, key=lambda d: gaps[d])]
            if len(names) < 10:
                continue

            def planned(d):
                if d in ranked:
                    p = ranked[d].iloc[0]["plan"]
                    return list(p.stints), list(p.ages or [0] * len(p.stints))
                s = state[d]
                return list(s.stints), list(s.ages)

            def car(d, stints, ages, pc=None):
                return Car(d, float(pace[d] if pc is None else pc), stints, ages, float(gaps[d]), str(team.get(d, "")))

            field = [car(d, *planned(d)) for d in names]
            if mode == "uncertain":
                fields = []
                for _ in range(N_FIELDS):
                    f = []
                    for d in names:
                        if d not in ranked:
                            f.append(car(d, *planned(d)))
                            continue
                        r = ranked[d].head(RIVAL_TOP)
                        w = np.exp(-(r["time"].to_numpy(float) - float(r["time"].iloc[0])) / RIVAL_TEMP)
                        p = r.iloc[int(rng.choice(len(r), p=w / w.sum()))]["plan"]
                        st, ag = _jitter_future(p.stints, p.ages or [0] * len(p.stints), k, rng)
                        f.append(car(d, st, ag, float(pace[d]) + 0.1 * rng.normal()))
                    fields.append(f)
            else:
                fields = None
            # the real rest of the race, from the real gaps at lap k
            real = [Car(d, real_full[d].pace, real_full[d].stints, real_full[d].ages, float(gaps[d]), real_full[d].team,
                        real_full[d].corr) for d in names]
            ev_after = [e for e in ctx.ev_list if e[0] > k]
            win_after = [w for w in ctx.wins if w[0] > k]
            scen = {"windows": win_after}
            for i, d in enumerate(names):
                a = ctx.acts[ctx.acts["Driver"] == d]
                if d not in ranked or a.empty or len(ranked[d]) < 2:
                    continue
                fi = field
                fs = None if fields is None else [[c if c.name != d else field[i] for c in f] for f in fields]
                ch = choose_by_position(ranked[d], fi, i, tg, ctx.circuit, ctx.season, ctx.pit_loss, overtake, sc_model=sc,
                                        seed=int(sk) % 10_000 + k, fields=fs, first_lap=k)
                tp_, pp = ch["time_plan"], ch["plan"]
                row = {"sk": sk, "race": f"{ctx.circuit} {ctx.season}", "lap": k, "frac": frac, "driver": d,
                       "pos_k": i + 1, "pos": int(a["pos"].iloc[0]), "time_pick": tp_.label + str(tp_.pit_laps),
                       "pos_pick": pp.label + str(pp.pit_laps), "changed": pp.stints != tp_.stints,
                       "pred_gain": float(ch.get("gain", 0.0)), "neutralised_after": bool(win_after)}
                if row["changed"]:
                    o_opt = Optimiser(oracle, setups[d])
                    plans, times = {}, {}
                    for key, p in (("time", tp_), ("pos", pp)):
                        rp = react_plan(o_opt, p, win_after)
                        plans[key] = (list(rp.stints), list(rp.ages or [0] * len(rp.stints)))
                        times[key] = o_opt.evaluate(rp.lengths, rp.ages, scen).time
                    res = compare_strategies(real, i, plans, otg, ctx.circuit, ctx.season, ctx.pit_loss, overtake,
                                             sc_model=sc, events=ev_after, runs=200, seed=int(sk) % 10_000,
                                             first_lap=k).set_index("strategy")
                    row["d_pos"] = float(res.loc["pos", "mean_pos"] - res.loc["time", "mean_pos"])
                    row["d_time"] = float(times["pos"] - times["time"])
                else:
                    row["d_pos"] = 0.0
                    row["d_time"] = 0.0
                rows.append(row)
        if verbose:
            r = pd.DataFrame(rows)
            rr = r[r["sk"] == sk] if len(r) else r
            print(f"[{time.time() - t0:5.0f}s] {ti}/{len(tests)} {ctx.circuit} {ctx.season}: "
                  f"{len(rr)} choices, changed {rr['changed'].mean() if len(rr) else 0:.0%}, "
                  f"d_pos {rr['d_pos'].mean() if len(rr) else 0:+.3f}", flush=True)
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame, n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Mean change in finishing position per choice (negative = places gained), with a 90%
    race-bootstrap interval, overall and per decision point."""
    rng = np.random.default_rng(seed)
    out = []
    for key, g in [("all", r)] + [(f"{f:.0%}", g) for f, g in r.groupby("frac")]:
        per = g.groupby("sk")["d_pos"].mean().to_numpy()
        if len(per) == 0:
            continue
        bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
        c = g[g["changed"]]
        out.append({"at": key, "choices": len(g), "races": len(per), "changed": g["changed"].mean(),
                    "d_pos": g["d_pos"].mean(), "lo": np.percentile(bs, 5), "hi": np.percentile(bs, 95),
                    "d_pos_if_changed": c["d_pos"].mean() if len(c) else 0.0,
                    "d_time_if_changed": c["d_time"].mean() if len(c) else 0.0,
                    "pred_gain_if_changed": c["pred_gain"].mean() if len(c) else 0.0})
    return pd.DataFrame(out)


if __name__ == "__main__":
    from . import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="uncertain")
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    res = evaluate(a.mode, a.start, a.limit)
    out = config.EVAL_DIR / "rolling" / f"live_position_{a.mode}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summarise(res).round(3).to_string(index=False))
