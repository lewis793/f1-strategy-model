"""Choose a strategy by simulated finishing position instead of clean-air time.

The optimiser ranks plans by expected race time for a car alone on track. Races are
decided by position: an undercut, staying out to keep track position or avoiding a pit
exit into traffic can be worth places while costing a little time. This module re-ranks
the optimiser's best candidates (sequences and their pit-lap variants) by simulating the
whole field (traffic, overtaking difficulty, safety-car risk) with common random numbers,
so the differences between candidates are not sampling noise.

Everything it uses is known before the race: the grid (qualifying order), pace from
qualifying, and every rival running its own time-optimal plan for its own tyre sets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .racesim import Car, TyreGrid, compare_strategies

# Candidates: the optimiser's ranked plans within MAX_GAP_S of the fastest (expected time),
# at most MAX_CANDIDATES. Stage 1 screens them with RUNS_SCREEN simulated races, stage 2
# re-runs the best KEEP (and the time pick) with RUNS_FINAL. A candidate replaces the time
# pick only if it gains at least MIN_GAIN places on average.
MAX_GAP_S = 15.0
MAX_CANDIDATES = 30
RUNS_SCREEN = 80
RUNS_FINAL = 300
KEEP = 6
MIN_GAIN = 0.10


def prerace_field(drivers: list[dict], overtake, n_pos: int = 25) -> list[Car]:
    """Cars in grid order. ``drivers``: [{name, pace, stints, ages, team?, corr?}] sorted by
    grid slot; start gaps are the typical gaps after lap 1 for each slot."""
    gaps = overtake.start_gaps(max(n_pos, len(drivers)))
    return [Car(d["name"], float(d["pace"]), list(d["stints"]), list(d["ages"]), float(gaps[i]),
                d.get("team", ""), d.get("corr")) for i, d in enumerate(drivers)]


def field_samples(field: list[Car], idx: int, rival_plans: dict[str, list], n: int = 8, pace_sd: float = 0.15,
                  jitter: int = 3, seed: int = 0) -> list[list[Car]]:
    """``n`` plausible versions of the pre-race field. Before the race nobody knows exactly
    what rivals will do: each rival draws a plan from its own top candidates
    (``rival_plans[name]`` = [(weight, stints, ages)]), shifts its stops by up to
    ``jitter`` laps, and its pace gets noise. Without this, the chooser learns to undercut
    rivals whose pit laps it 'knows', which doesn't hold up in real races."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        cars = []
        for j, c in enumerate(field):
            if j == idx or c.name not in rival_plans:
                cars.append(c)
                continue
            opts = rival_plans[c.name]
            w = np.array([o[0] for o in opts], float)
            _, stints, ages = opts[rng.choice(len(opts), p=w / w.sum())]
            st = [list(x) for x in stints]
            for k in range(len(st) - 1):                     # move stop k, keep stints >= 3 laps
                lo, hi = st[k][1] + 2 - st[k][2], st[k + 1][2] - 2 - st[k][2]
                d = int(np.clip(rng.integers(-jitter, jitter + 1), lo, hi))
                st[k][2] += d
                st[k + 1][1] += d
            cars.append(Car(c.name, c.pace + pace_sd * rng.normal(), [tuple(x) for x in st], list(ages),
                            c.start_gap, c.team, c.corr))
        out.append(cars)
    return out


def rival_options(ranked: pd.DataFrame, k: int = 5, temp: float = 3.0) -> list:
    """A rival's plausible plans: its top-k by expected time, weighted exp(-gap / temp)."""
    r = ranked.head(k)
    gap = (r["time"] - r["time"].iloc[0]).to_numpy(float)
    return [(float(np.exp(-g / temp)), list(p.stints), list(p.ages or [0] * len(p.stints)))
            for g, p in zip(gap, r["plan"])]


def candidates(ranked: pd.DataFrame, max_gap: float = MAX_GAP_S, k: int = MAX_CANDIDATES) -> pd.DataFrame:
    if ranked.empty:
        return ranked
    gap = ranked["time"] - ranked["time"].iloc[0]
    c = ranked[gap <= max_gap].copy()
    c["key"] = c["label"] + "@" + c["pit_laps"].map(lambda p: ",".join(map(str, p)))
    return c.drop_duplicates("key").head(k)


def choose_by_position(ranked: pd.DataFrame, field: list[Car], idx: int, tg: TyreGrid, circuit: str, season: int,
                       pit_loss: float, overtake, sc_model=None, seed: int = 0, min_gain: float = MIN_GAIN,
                       runs_screen: int = RUNS_SCREEN, runs_final: int = RUNS_FINAL, keep: int = KEEP,
                       fields: list[list[Car]] | None = None, first_lap: int = 1, events=None) -> dict:
    """Re-rank the optimiser's candidates for car ``idx`` of ``field`` by simulated finishing
    position. Returns {plan, time_plan, table} where ``table`` has mean_pos / time per
    candidate from the final stage and ``plan`` is the chosen Strategy. ``fields``: several
    versions of the field (``field_samples``) to average over; default just ``field``."""
    cand = candidates(ranked)
    time_plan = ranked.iloc[0]["plan"]
    if len(cand) < 2:
        return {"plan": time_plan, "time_plan": time_plan, "table": pd.DataFrame()}
    plans = {r.key: (list(r.plan.stints), list(r.plan.ages or [0] * len(r.plan.stints))) for r in cand.itertuples()}
    by_key = {r.key: r.plan for r in cand.itertuples()}
    t0 = cand.iloc[0]["key"]
    fields = fields or [field]

    def sim(pl, runs):
        parts = [compare_strategies(f, idx, pl, tg, circuit, season, pit_loss, overtake, sc_model=sc_model,
                                    seed=seed + i, runs=max(10, runs // len(fields)), first_lap=first_lap,
                                    events=events).set_index("strategy")
                 for i, f in enumerate(fields)]
        out = parts[0][["label"]].copy()
        for col in ("mean_pos", "time", "p_points"):
            out[col] = sum(p[col] for p in parts) / len(parts)
        out["p10"] = parts[0]["p10"]
        out["p90"] = parts[0]["p90"]
        return out.sort_values(["mean_pos", "time"])

    s1 = sim(plans, runs_screen)
    top = list(dict.fromkeys([t0] + list(s1.index[:keep])))
    s2 = sim({k: plans[k] for k in top}, runs_final)
    best = s2["mean_pos"].idxmin()
    gain = float(s2.loc[t0, "mean_pos"] - s2.loc[best, "mean_pos"])
    choice = best if gain >= min_gain else t0
    table = s2[["label", "mean_pos", "p10", "p90", "p_points", "time"]].copy()
    table["time_gap"] = [float(cand.set_index("key").loc[k, "time"] - cand.iloc[0]["time"]) for k in table.index]
    return {"plan": by_key[choice], "time_plan": time_plan, "gain": gain if choice != t0 else 0.0,
            "table": table.sort_values("mean_pos")}
