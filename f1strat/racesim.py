"""Monte Carlo race simulation of the whole field, with track position.

Each car has a pace (s/lap, its intercept: car + driver on the day), a strategy (stints
and set ages) and a start gap after lap 1. Every lap, every car's free-air lap time is

    pace + tyre delta(compound, lap, tyre life) + noise (+ pit loss on its in-lap)

Cars are then resolved in running order. A car that would catch the car ahead is
either let through by an overtake (probability from :class:`~f1strat.position.
OvertakeModel`: pace advantage, gap, circuit, season) or held up behind it. A car
within 1.5 s of the car ahead also loses the fitted dirty-air time. Pitting cars do not
interact (pit-lane passes are free).

Neutralisations: under an SC or red flag every car circulates at the same speed and the
field bunches up (gaps reset to ``SC_SPACING`` in running order each lap), stops cost
``pit_factor`` × the green loss (0 for a red flag); under a VSC gaps are kept. Without a
given event list, each run samples its first event from the SC model; cars react by
moving their next stop to the neutralisation if it was due within ``REACT_LAPS``.

All runs are vectorised over the run axis, so a few hundred runs of a 20-car race
take well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS
from .model import DIRTY_AIR_S
from .strategy import ABBR, Optimiser, RaceSetup, Strategy
from .tyres import Inventory

SC_SPACING = 0.7      # s between cars behind the safety car / at a red-flag restart
HOLD_GAP = 0.3        # s: a car that cannot pass stays this far behind
PASS_MARGIN = 0.15    # s: a car that passes ends up at least this far ahead
REACT_LAPS = 10       # move the next stop to the neutralisation if due within this many laps
MIN_STINT = 3
CLEAN_AIR_S = 2.0     # s: laps further than this behind the next car count as clean air
KINDS = ("SC", "VSC", "RED")


@dataclass
class Car:
    name: str
    pace: float                              # s/lap, relative (lower = faster)
    stints: list[tuple[str, int, int]]       # (compound, first lap, last lap)
    ages: list[int] = field(default_factory=list)
    start_gap: float = 0.0                   # gap to the leader at the end of lap 1
    team: str = ""
    corr: dict | None = None                 # car-specific tyre correction {off: {c: s}, slope: {c: s/10 laps}}

    @property
    def label(self) -> str:
        ages = self.ages or [0] * len(self.stints)
        return "-".join(ABBR.get(c, "?") + (f"({a})" if a else "") for (c, _, _), a in zip(self.stints, ages))


def stints_from_lengths(lengths: list[tuple[str, int]], total: int) -> list[tuple[str, int, int]]:
    """[(compound, n_laps)] → [(compound, start, end)], last stint stretched/cut to ``total``."""
    out, s = [], 1
    for i, (c, n) in enumerate(lengths):
        e = total if i == len(lengths) - 1 else min(s + int(n) - 1, total - 1)
        out.append((c, s, e))
        s = e + 1
    return out


class TyreGrid:
    """Tyre deltas for every compound / lap / tyre life of one race (from a lap model)."""

    def __init__(self, model, circuit: str, season: int, total: int, track_temp: float | None = None,
                 max_age: int = 45):
        inv = Inventory({c: [0, max_age] for c in DRY_COMPOUNDS})
        opt = Optimiser(model, RaceSetup(circuit, season, total, 20.0, track_temp=track_temp, inventory=inv))
        self.grid, self.N, self.L = opt.grid, total, opt.L
        self.opt = opt          # the engine path builds its input from this

    def delta(self, c: str, laps: np.ndarray, lives: np.ndarray) -> np.ndarray:
        g = self.grid.get(c)
        if g is None:                        # wet/unknown compound: medium as a stand-in
            g = self.grid["MEDIUM"]
        return g[laps, np.clip(lives, 1, self.L)]


def react(stints, ages, k0: int):
    """Move the next stop to lap ``k0`` (a neutralisation) if it was due within REACT_LAPS."""
    for i, (c, s, e) in enumerate(stints[:-1]):
        if s <= k0 <= e:
            if e - k0 <= REACT_LAPS and k0 - s + 1 >= MIN_STINT and e != k0:
                new = list(stints)
                new[i] = (c, s, k0)
                c2, _, e2 = new[i + 1]
                new[i + 1] = (c2, k0 + 1, e2)
                return new, ages
            break
    return stints, ages


def _tables(car: Car, tg: TyreGrid, N: int, pit_loss: float, events, pit_factor: dict, reacts: bool):
    """Per-lap tyre delta, pit cost and in-lap flag for one car under one event list."""
    stints, ages = car.stints, car.ages or [0] * len(car.stints)
    if events and reacts:
        for k0 in sorted(e[0] for e in events):          # a due stop moves to each neutralisation
            stints, ages = react(stints, ages, k0)
    delta = np.zeros(N + 1)
    off = (car.corr or {}).get("off", {})
    slope = (car.corr or {}).get("slope", {})
    for (c, s, e), a in zip(stints, ages):
        laps = np.arange(s, e + 1)
        lives = a + laps - s + 1
        delta[s:e + 1] = tg.delta(c, laps, lives) + off.get(c, 0.0) + slope.get(c, 0.0) * np.clip(lives, 1, tg.L) / 10.0
    pit = np.zeros(N + 1)
    inlap = np.zeros(N + 1, bool)
    for _, _, e in stints[:-1]:
        pit[e] = pit_loss
        inlap[e] = True
    for k0, k1, kind in events or ():
        delta[k0:k1 + 1] = 0.0
        f = pit_factor.get(kind, 0.5)
        for e in range(k0, max(k0, k1 - 1) + 1):
            if inlap[e]:
                pit[e] = pit_loss * f
    return delta, pit, inlap


MAX_EVENTS = 3      # neutralisations sampled per simulated race


def sample_events(sc_model, circuit: str, N: int, runs: int, rng, scale: float = 1.0,
                  first_lap: int = 1) -> list[tuple]:
    """Neutralisations per run: ((start, end, kind), ...), possibly empty. Walks the race lap
    by lap with the SC model's hazard; after an event ends, another can start (half of the
    races with one neutralisation have more, about what independent events predict)."""
    hz = sc_model.lap_hazard(circuit, N, scale)
    H = np.stack([hz[k] for k in KINDS])                      # (kinds, N+1)
    cum = np.cumsum(H, axis=0)
    dur = [int(sc_model.duration.get(k, 3)) for k in KINDS]
    out = []
    for _ in range(runs):
        u = rng.random(N + 1)
        evs, j = [], first_lap + 1
        while j <= N and len(evs) < MAX_EVENTS:
            k = int(np.searchsorted(cum[:, j], u[j], side="right"))
            if k < len(KINDS):
                end = min(N, j + dur[k])
                evs.append((j, end, KINDS[k]))
                j = end + 1
            else:
                j += 1
        out.append(tuple(evs))
    return out


@dataclass
class SimResult:
    names: list[str]
    T: np.ndarray            # (runs, cars) race time from the end of lap 1
    pos: np.ndarray          # (runs, cars) finishing position (1 = winner)
    lap_pos: np.ndarray | None = None   # (runs, laps+1) position of the focus car by lap
    events: list = field(default_factory=list)
    passes: float = 0.0      # mean on-track passes per race
    held: float = 0.0        # mean car-laps held up behind another car

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({"car": self.names, "mean_pos": self.pos.mean(0), "median_pos": np.median(self.pos, 0),
                             "p_win": (self.pos == 1).mean(0), "p_podium": (self.pos <= 3).mean(0),
                             "mean_time": self.T.mean(0) - self.T.mean(0).min()}).sort_values("mean_pos")


def simulate(cars: list[Car], tg: TyreGrid, circuit: str, season: int, pit_loss: float, overtake,
             sc_model=None, events: list | None = None, runs: int = 200, seed: int = 0, sc_scale: float = 1.0,
             traffic: bool = True, dirty: float = 0.49, focus: int | None = None,
             noise: float | None = None, first_lap: int = 1) -> SimResult:
    """Simulate laps ``first_lap``+1..N (default 2..N; ``start_gap`` = gap to the leader at the
    end of ``first_lap``). ``events``: realised neutralisations [(start, end, kind)] for
    every run (no reaction: the given strategies are what happened); otherwise sampled
    from ``sc_model`` per run (cars react)."""
    N, C, R = tg.N, len(cars), runs
    rng = np.random.default_rng(seed)
    pit_factor = dict(getattr(sc_model, "pit_factor", None) or {"SC": 0.58, "VSC": 0.79, "RED": 0.0})
    if events is not None:
        run_events = [tuple(tuple(e) for e in events)] * R
        reacts = False
    elif sc_model is not None:
        run_events = sample_events(sc_model, circuit, N, R, rng, sc_scale, first_lap=first_lap)
        reacts = True
    else:
        run_events, reacts = [()] * R, False
    keys = sorted(set(run_events), key=str)
    kidx = np.array([keys.index(e) for e in run_events])
    D = np.zeros((len(keys), C, N + 1))
    P = np.zeros((len(keys), C, N + 1))
    IN = np.zeros((len(keys), C, N + 1), bool)
    NK = np.zeros((len(keys), N + 1), int)          # 0 green, 1 SC, 2 VSC, 3 RED
    for ki, ev in enumerate(keys):
        for ci, car in enumerate(cars):
            D[ki, ci], P[ki, ci], IN[ki, ci] = _tables(car, tg, N, pit_loss, ev, pit_factor, reacts)
        for k0, k1, kind in ev:
            NK[ki, k0:k1 + 1] = KINDS.index(kind) + 1
    pace = np.array([c.pace for c in cars], float)
    sd = overtake.lap_noise if noise is None else noise
    logit0 = overtake.logit(circuit, season)
    T = np.tile(np.array([c.start_gap for c in cars], float), (R, 1)) + rng.normal(0, 0.15, (R, C))
    ar = np.arange(R)
    n_pass = np.zeros(R)
    n_held = np.zeros(R)
    lap_pos = np.zeros((R, N + 1)) if focus is not None else None
    for L in range(max(first_lap, 1) + 1, N + 1):
        d, p, inl = D[kidx, :, L], P[kidx, :, L], IN[kidx, :, L]
        nk = NK[kidx, L]
        green = nk == 0
        expected = pace + d
        free = T + np.where(green[:, None], expected + rng.normal(0, sd, (R, C)), 0.0) + p
        if traffic:
            order = np.argsort(T, axis=1)
            Tn = free.copy()
            first = order[:, 0]
            tail_T, tail_c = Tn[ar, first], first
            for r in range(1, C):
                i = order[:, r]
                gap = T[ar, i] - T[ar, order[:, r - 1]]
                j = tail_c
                # one car pitting: no on-track fight (the stop decides). Both pitting on the
                # same lap: they stay in order through the pit lane, like on track.
                busy = (inl[ar, i] ^ inl[ar, j]) | ~green
                cand = free[ar, i] + np.where(busy, 0.0, dirty * np.clip((DIRTY_AIR_S - gap) / DIRTY_AIR_S, 0, 1))
                conflict = ~busy & (cand < tail_T + HOLD_GAP)
                adv = expected[ar, j] - expected[ar, i]
                gap_j = np.maximum(T[ar, i] - T[ar, j], 0.0)
                pp = 1.0 / (1.0 + np.exp(-(logit0 + overtake.b_adv * np.clip(adv, -3, 3) + overtake.b_gap * gap_j)))
                passed = rng.random(R) < pp
                new = np.where(conflict & passed, np.minimum(cand, tail_T - PASS_MARGIN),
                               np.where(conflict, tail_T + HOLD_GAP, cand))
                Tn[ar, i] = new
                n_pass += conflict & passed
                n_held += conflict & ~passed
                later = new > tail_T
                tail_T = np.where(later, new, tail_T)
                tail_c = np.where(later, i, tail_c)
        else:
            Tn = free
        bunch = (nk == 1) | (nk == 3)
        if bunch.any():
            o = np.argsort(Tn[bunch], axis=1)
            sub = Tn[bunch]
            lead = sub.min(axis=1, keepdims=True)
            rows = np.arange(sub.shape[0])[:, None]
            sub[rows, o] = lead + SC_SPACING * np.arange(C)[None, :]
            Tn[bunch] = sub
        T = Tn
        if focus is not None:
            lap_pos[:, L] = (T < T[:, [focus]]).sum(axis=1) + 1
    pos = np.argsort(np.argsort(T, axis=1), axis=1) + 1
    return SimResult([c.name for c in cars], T, pos, lap_pos, run_events, float(n_pass.mean()), float(n_held.mean()))


def _engine_sim(cars: list[Car], tg: TyreGrid, circuit: str, season: int, pit_loss: float, overtake, *,
                sc_model=None, events=None, runs: int = 200, seed: int = 0, sc_scale: float = 1.0,
                traffic: bool = True, dirty: float = 0.49, focus: int = 0, plans: list | None = None,
                first_lap: int = 1) -> dict:
    """Run the Rust engine's field simulation (same rules as :func:`simulate`)."""
    from . import core
    race, grid = core.race_input(tg.opt, sc_model, sc_scale=sc_scale, use_sc=sc_model is not None)
    race["pit_loss"] = float(pit_loss)
    sim = {"race": race, "focus": int(focus), "runs": int(runs), "seed": int(seed), "traffic": bool(traffic),
           "dirty": float(dirty), "plans": plans or [], "first_lap": int(first_lap),
           "cars": [{"name": c.name, "pace": float(c.pace), "stints": [[x[0], int(x[1]), int(x[2])] for x in c.stints],
                     "ages": [int(a) for a in (c.ages or [0] * len(c.stints))], "start_gap": float(c.start_gap),
                     "correction": c.corr}
                    for c in cars],
           "overtake": {"logit": float(overtake.logit(circuit, season)), "b_adv": float(overtake.b_adv),
                        "b_gap": float(overtake.b_gap), "lap_noise": float(overtake.lap_noise)},
           "events": [[int(a), int(b), str(k)] for a, b, k in events] if events is not None else None}
    return core.call("simulate", race, grid, sim=sim)


def _engine_ok(cars: list[Car], tg: TyreGrid) -> bool:
    from . import core
    return core.available() and all(c in tg.grid for car in cars for c, _, _ in car.stints)


def field_positions(cars: list[Car], tg: TyreGrid, circuit: str, season: int, pit_loss: float, overtake,
                    **kw) -> tuple[np.ndarray, float]:
    """Mean finishing position of every car with everyone on their given strategy (+ passes/race)."""
    if _engine_ok(cars, tg):
        out = _engine_sim(cars, tg, circuit, season, pit_loss, overtake, **kw)
        return np.asarray(out["mean_pos"], float), float(out["passes"])
    res = simulate(cars, tg, circuit, season, pit_loss, overtake, **kw)
    return res.pos.mean(0), res.passes


def compare_strategies(base_cars: list[Car], idx: int, plans: dict[str, tuple[list, list]], tg: TyreGrid,
                       circuit: str, season: int, pit_loss: float, overtake, **kw) -> pd.DataFrame:
    """Simulate the field once per candidate strategy for car ``idx`` (common random
    numbers: same seed, same events), and summarise that car's result. Columns ``pos``
    (finishing position per run) and ``lap_p10/p50/p90`` (running position from lap 2)
    carry the detail for charts. Uses the Rust engine when it is built."""
    if _engine_ok(base_cars, tg):
        plist = [{"label": name, "stints": [[x[0], int(x[1]), int(x[2])] for x in st], "ages": [int(a) for a in ag]}
                 for name, (st, ag) in plans.items()]
        out = _engine_sim(base_cars, tg, circuit, season, pit_loss, overtake, focus=idx, plans=plist, **kw)
        df = pd.DataFrame(out["rows"])
        for c in ("pos", "lap_p10", "lap_p50", "lap_p90"):
            df[c] = df[c].map(lambda v: np.asarray(v, float))
        return df.sort_values(["mean_pos", "time"]).reset_index(drop=True)
    rows = []
    for name, (stints, ages) in plans.items():
        cars = list(base_cars)
        c0 = cars[idx]
        cars[idx] = Car(c0.name, c0.pace, stints, ages, c0.start_gap, c0.team, c0.corr)
        res = simulate(cars, tg, circuit, season, pit_loss, overtake, focus=idx, **kw)
        p = res.pos[:, idx]
        rows.append({"strategy": name, "label": cars[idx].label, "mean_pos": p.mean(), "median_pos": float(np.median(p)),
                     "p10": float(np.percentile(p, 10)), "p90": float(np.percentile(p, 90)),
                     "p_win": (p == 1).mean(), "p_podium": (p <= 3).mean(), "p_points": (p <= 10).mean(),
                     "time": res.T[:, idx].mean(), "pos": p.astype(float), "passes": res.passes,
                     "lap_p10": np.percentile(res.lap_pos, 10, axis=0)[2:],
                     "lap_p50": np.percentile(res.lap_pos, 50, axis=0)[2:],
                     "lap_p90": np.percentile(res.lap_pos, 90, axis=0)[2:]})
    df = pd.DataFrame(rows)
    df["time"] -= df["time"].min()
    return df.sort_values(["mean_pos", "time"]).reset_index(drop=True)


def strategy_from_plan(plan: Strategy) -> tuple[list, list]:
    return list(plan.stints), list(plan.ages or [0] * len(plan.stints))


# --------------------------------------------------------------------------- real races

def race_paces(race: pd.DataFrame, model) -> pd.Series:
    """Driver -> pace on the day (median of clean lap time minus the model's tyre delta),
    relative to the fastest."""
    clean = race[race["IsClean"] & race["Compound"].isin(DRY_COMPOUNDS)].copy()
    clean["r"] = clean["LapTimeFC"].to_numpy() - model.predict_delta(clean)
    # Clean air only where possible: laps stuck behind another car would make a car look
    # slower than it is, and the simulation adds the traffic itself.
    gap = pd.to_numeric(clean.get("IntervalAhead"), errors="coerce") if "IntervalAhead" in clean else None
    if gap is not None:
        free = clean[(gap > CLEAN_AIR_S) | (clean.get("Position") == 1)]
        n_free = free.groupby("Driver").size()
        p_free = free.groupby("Driver")["r"].median()
    else:
        n_free, p_free = pd.Series(dtype=float), pd.Series(dtype=float)
    p = clean.groupby("Driver")["r"].median()
    p = p_free.where(n_free.reindex(p_free.index) >= 8).reindex(p.index).fillna(p)
    return p - p.min()


def field_from_race(race: pd.DataFrame, model, overtake) -> list[Car]:
    """The real field of a past race: actual strategies, pace on the day, gaps after lap 1.
    Drivers who did not run at least 90% of the race are left out; lapped finishers'
    last stint is stretched to the full distance."""
    from .evaluate import actual_strategies
    N = int(race["TotalLaps"].iloc[0])
    acts = actual_strategies(race)
    pace = race_paces(race, model)
    lap1 = race[race["LapNumber"] == 1].set_index("Driver")
    g1 = pd.to_numeric(lap1["GapToLeader"], errors="coerce")
    p1 = lap1["Position"]
    typical = overtake.start_gaps(25)
    team = race.groupby("Driver")["Team"].first()
    cars = []
    for _, a in acts.iterrows():
        d = a["Driver"]
        if d not in pace.index or any(c not in DRY_COMPOUNDS for c, _ in a["stints"]):
            continue
        gap = g1.get(d, np.nan)
        if not np.isfinite(gap):
            pos = p1.get(d, np.nan)
            gap = typical[int(pos) - 1] if np.isfinite(pos) and 1 <= pos <= 25 else typical[-1]
        tm = str(team.get(d, ""))
        corr = model.team_correction(tm, int(race["Season"].iloc[0])) if hasattr(model, "team_correction") else None
        cars.append(Car(d, float(pace[d]), stints_from_lengths(a["stints"], N), list(a["ages"]),
                        float(gap), tm, corr if corr and (corr["off"] or corr["slope"]) else None))
    return cars
