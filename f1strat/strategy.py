"""Race strategy optimiser.

For a race setup we predict the lap-time delta for every (compound, lap, tyre life)
combination in one batch, then for each compound sequence find the optimal pit laps
exactly with dynamic programming over the stint boundaries.

Tyre sets come from an :class:`~f1strat.tyres.Inventory`: each stint uses one set, a
sequence is only feasible if the sets exist, and a used set starts its stint with its
existing age (a 3-lap qualifying soft is not a new soft).

With a :class:`~f1strat.safety.SCModel`, plans are ranked by **expected** race time
over neutralisation scenarios (none, or an SC / VSC / red flag starting on lap k).
In each scenario the plan is followed until the event and the rest of the race is
then re-optimised knowing about it (pit now at the reduced cost, or stay out), which
is what a team does. A plan's value therefore includes the options it keeps open.

All times are relative to the driver's intercept (their pace on the day), so they
compare strategies but are not absolute race times unless ``base_lap_time`` is set.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG, start_fuel_kg
from .tyres import Inventory

ABBR = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}
MAX_REACTION_STOPS = 2      # stops considered after a neutralisation
TIE_EPS = 1e-9              # costs within this many seconds are a tie (earliest stop wins)


def _use_engine() -> bool:
    """Use the Rust engine (core/, identical results, ~25x faster) unless it isn't built or
    F1STRAT_PY_OPTIMISER=1 asks for the pure-Python reference (parity tests)."""
    if os.environ.get("F1STRAT_PY_OPTIMISER") == "1":
        return False
    from . import core
    return core.available()


def _plan(d: dict) -> "Strategy":
    return Strategy([(c, int(s), int(e)) for c, s, e in d["stints"]], float(d["time"]), [int(a) for a in d["ages"]])


# Pirelli's per-set lap limits (laps counted over the whole weekend, so laps already on a
# used set count too, as tyre life does here). Lusail: 18 (2023, after sidewall failures),
# none in 2024, 25 (2025), 27 (2026). Over 57 laps 25/27 force at least two stops.
STINT_CAPS: dict[tuple[str, int], int] = {("Lusail", 2023): 18, ("Lusail", 2025): 25, ("Lusail", 2026): 27}


def stint_cap(circuit: str, season: int) -> int | None:
    """Regulatory maximum laps on one set of tyres, if any."""
    return STINT_CAPS.get((circuit, int(season)))


def mandatory_min_stops(circuit: str, season: int) -> int:
    """Sporting-regulation minimum stops (Monaco has required two stops since 2025)."""
    if circuit == "Monte Carlo" and season >= 2025:
        return 2
    return 1


@dataclass
class RaceSetup:
    circuit: str
    season: int
    total_laps: int
    pit_loss: float
    track_temp: float | None = None
    team: str | None = None
    inventory: Inventory | None = None  # None → unlimited new sets
    start_tyre_age: int = 0             # only without an inventory: laps on the starting set
    compounds: tuple = DRY_COMPOUNDS
    min_stops: int = 1
    max_stops: int = 3
    min_stint: int = 5
    max_stint: dict = field(default_factory=dict)  # compound -> max tyre life (overrides data limit)
    stint_slack: float = 1.05           # allow this much beyond the observed tyre life
    base_lap_time: float | None = None  # empty-tank reference lap, for absolute times


@dataclass
class Strategy:
    stints: list[tuple[str, int, int]]  # (compound, first lap, last lap)
    time: float                         # sum of predicted deltas + pit losses (seconds)
    ages: list[int] = field(default_factory=list)  # set age at the start of each stint

    @property
    def name(self) -> str:
        return "-".join(ABBR[c] for c, _, _ in self.stints)

    @property
    def label(self) -> str:
        """Name with used sets marked, e.g. ``S(3)-H``."""
        ages = self.ages or [0] * len(self.stints)
        return "-".join(ABBR[c] + (f"({a})" if a else "") for (c, _, _), a in zip(self.stints, ages))

    @property
    def stops(self) -> int:
        return len(self.stints) - 1

    @property
    def pit_laps(self) -> list[int]:
        return [end for _, _, end in self.stints[:-1]]

    @property
    def lengths(self) -> list[tuple[str, int]]:
        return [(c, e - s + 1) for c, s, e in self.stints]


class Optimiser:
    def __init__(self, model, setup: RaceSetup):
        self.model = model
        self.setup = setup
        self.N = setup.total_laps
        if setup.inventory is None:
            self.inv = Inventory({c: [0] * (setup.max_stops + 1) for c in setup.compounds})
            self.first_extra = setup.start_tyre_age
        else:
            self.inv = Inventory({c: setup.inventory.ages(c) for c in setup.compounds
                                  if setup.inventory.count(c)})
            self.first_extra = 0
        self.compounds = self.inv.compounds()
        max_age = max([a for c in self.compounds for a in self.inv.ages(c)] + [0]) + self.first_extra
        self.L = self.N + max_age + 1
        self.grid = self._build_grid()                         # compound -> [lap, life]
        self.limits = {c: self._life_limit(c) for c in self.compounds}
        self._cost_cache: dict = {}
        self._masked: dict = {}

    # ------------------------------------------------------------------ grid
    def _build_grid(self) -> dict[str, np.ndarray]:
        s, N, L = self.setup, self.N, self.L
        laps, lives = np.meshgrid(np.arange(1, N + 1), np.arange(1, L + 1), indexing="ij")
        frames = [pd.DataFrame({
            "Compound": c, "LapNumber": laps.ravel(), "TyreLife": lives.ravel(),
            "RaceProgress": laps.ravel() / N, "Circuit": s.circuit, "Season": s.season,
            "Team": s.team or "UNKNOWN",
            "TrackTemp": s.track_temp if s.track_temp is not None else np.nan,
        }) for c in self.compounds]
        pred = self.model.predict_delta(pd.concat(frames, ignore_index=True)).reshape(len(self.compounds), N, L)
        out = {}
        for i, c in enumerate(self.compounds):
            g = np.full((N + 1, L + 1), np.nan)
            g[1:, 1:] = pred[i]
            out[c] = g
        return out

    def _life_limit(self, compound: str) -> int:
        cap = stint_cap(self.setup.circuit, self.setup.season)
        if compound in self.setup.max_stint:
            lim = int(self.setup.max_stint[compound])
        else:
            lim = self.model.tyre_life_limit(self.setup.circuit, compound, self.setup.season) * self.setup.stint_slack
            lim = int(max(lim, self.setup.min_stint + 1))
        return min(lim, cap) if cap else lim          # a regulatory cap always applies

    @staticmethod
    def windows(scen: dict | None) -> tuple:
        """Neutralised windows of a scenario: ((start, end, pit_factor), ...). A scenario
        is either one event (start/end/pit_factor) or several (``windows``)."""
        if scen is None:
            return ()
        if scen.get("windows"):
            return tuple(tuple(w) for w in scen["windows"])
        if scen.get("start") is None:
            return ()
        return ((scen["start"], scen["end"], scen["pit_factor"]),)

    def _g(self, c: str, scen: dict | None) -> np.ndarray:
        """Delta grid, with laps under neutralisation zeroed (everyone circulates at SC pace)."""
        win = self.windows(scen)
        if not win:
            return self.grid[c]
        key = (c, win)
        if key not in self._masked:
            g = self.grid[c].copy()
            for k0, k1, _ in win:
                g[k0:k1 + 1, 1:] = 0.0
            self._masked[key] = g
        return self._masked[key]

    def _pitvec(self, scen: dict | None) -> np.ndarray:
        """Cost of a stop at the end of lap e (index e). Under a neutralisation the stop
        is cheap from the deployment lap until the lap before the restart."""
        win = self.windows(scen)
        cache = self.__dict__.setdefault("_pit_cache", {})
        if win not in cache:
            p = np.full(self.N + 1, self.setup.pit_loss)
            for k0, k1, f in win:
                p[k0:max(k0, k1 - 1) + 1] = self.setup.pit_loss * f
            cache[win] = p
        return cache[win]

    def _costs(self, c: str, age0: int, scen: dict | None = None) -> np.ndarray:
        """C[s, e] = summed delta for a stint on laps s..e on a set of age ``age0``.
        Infeasible stints (too short / beyond the tyre-life limit) are +inf."""
        key = (c, age0, self.windows(scen))
        if key in self._cost_cache:
            return self._cost_cache[key]
        N, g = self.N, self._g(c, scen)
        C = np.full((N + 1, N + 1), np.inf)
        limit = self.limits[c]
        for s in range(1, N + 1):
            n = N - s + 1
            diag = g[s:s + n, age0 + 1: age0 + 1 + n].diagonal()
            lengths = np.arange(1, len(diag) + 1)
            ok = (lengths >= self.setup.min_stint) & (age0 + lengths <= limit)
            C[s, s:s + len(diag)] = np.where(ok, np.cumsum(diag), np.inf)
        self._cost_cache[key] = C
        return C

    def _row(self, c: str, life_k: int, k: int, done: int, scen: dict | None) -> np.ndarray:
        """Cost of continuing the current set from lap k to each end lap e (index e).
        ``life_k``: tyre life on lap k; ``done``: laps already run on this set this race."""
        N, g = self.N, self._g(c, scen)
        row = np.full(N + 1, np.inf)
        n = min(N - k + 1, self.L - life_k + 1)
        if n <= 0:
            return row
        vals = g[np.arange(k, k + n), np.arange(life_k, life_k + n)]
        csum = np.cumsum(vals)
        lengths = np.arange(1, n + 1)
        ok = (done + lengths >= self.setup.min_stint) & (life_k - 1 + lengths <= self.limits[c])
        row[k:k + n] = np.where(ok, csum, np.inf)
        return row

    # ------------------------------------------------------------------ core DP
    def _solve(self, k: int, row0: np.ndarray, tail: list[tuple[str, int]], scen: dict | None):
        """Best completion from lap k: current set costs ``row0``, then one stint per
        (compound, set age) in ``tail``. Returns (cost, [(c, start, end), ...]) or None."""
        N = self.N
        best = row0
        pit = self._pitvec(scen)
        back = []
        for c, a in tail:
            C = self._costs(c, a, scen)
            M = (best + pit)[:-1, None] + C[1:, :]
            # ties within TIE_EPS go to the earliest stop (float noise must not decide between
            # equivalent plans; the Rust engine uses the same rule)
            arg = np.argmax(M <= M.min(axis=0) + TIE_EPS, axis=0)
            best = M[arg, np.arange(N + 1)]
            back.append(arg + 1)
        total = best[N]
        if not np.isfinite(total):
            return None
        segs, end = [], N
        for (c, _), starts in zip(reversed(tail), reversed(back)):
            s = int(starts[end])
            segs.append((c, s, end))
            end = s - 1
        segs.append((None, k, end))
        segs.reverse()
        return float(total), segs

    def _assignments(self, seq: tuple[str, ...]) -> list[tuple[int, ...]]:
        """Distinct ways to give each stint of ``seq`` a set (freshest sets only)."""
        need = {c: seq.count(c) for c in set(seq)}
        if any(self.inv.count(c) < n for c, n in need.items()):
            return []
        per = {c: sorted(set(itertools.permutations(self.inv.freshest(c, n)))) for c, n in need.items()}
        out = set()
        for combo in itertools.product(*per.values()):
            it = {c: iter(p) for c, p in zip(per.keys(), combo)}
            out.add(tuple(next(it[c]) for c in seq))
        return sorted(out)

    def best_for_sequence(self, seq: tuple[str, ...], first_end: int | None = None) -> Strategy | None:
        """Optimal pit laps for ``seq`` (optionally forcing the first stop's lap)."""
        best = None
        for ages in self._assignments(seq):
            a0 = ages[0] + self.first_extra
            row0 = self._row(seq[0], a0 + 1, 1, 0, None)
            if first_end is not None:
                keep = row0[first_end]
                row0 = np.full_like(row0, np.inf)
                row0[first_end] = keep
            res = self._solve(1, row0, list(zip(seq[1:], ages[1:])), None)
            if res is None:
                continue
            cost, segs = res
            stints = [(seq[0], 1, segs[0][2])] + [(c, s, e) for c, s, e in segs[1:]]
            st = Strategy(stints, cost, [a0] + list(ages[1:]))   # pit losses are inside cost
            if best is None or st.time < best.time:
                best = st
        return best

    def sequences(self):
        s = self.setup
        min_stops = max(s.min_stops, mandatory_min_stops(s.circuit, s.season))
        for stops in range(min_stops, max(s.max_stops, min_stops) + 1):
            for seq in itertools.product(self.compounds, repeat=stops + 1):
                if len(set(seq)) >= 2:
                    yield seq

    def green_strategies(self) -> list[Strategy]:
        rows = [st for seq in self.sequences() if (st := self.best_for_sequence(seq)) is not None]
        return sorted(rows, key=lambda r: r.time)

    # ------------------------------------------------------------------ SC-aware
    def _remainder(self, k: int, plan: Strategy, scen: dict, memo: dict) -> float:
        """Best time for laps k..N under ``scen`` given ``plan`` was followed to lap k-1."""
        i = next(j for j, (_, s, e) in enumerate(plan.stints) if s <= k <= e)
        c, s_i, _ = plan.stints[i]
        a_i = plan.ages[i] if plan.ages else 0
        life_k = a_i + (k - s_i) + 1
        used = frozenset(cc for cc, _, _ in plan.stints[:i + 1])
        left = {cc: list(self.inv.ages(cc)) for cc in self.compounds}
        for j, (cc, _, _) in enumerate(plan.stints[:i + 1]):
            a = (plan.ages[j] if plan.ages else 0) - (self.first_extra if j == 0 else 0)
            if a in left[cc]:
                left[cc].remove(a)
            elif left[cc]:
                left[cc].pop(0)
        stops_left = self.setup.max_stops - i
        min_left = max(self.setup.min_stops, mandatory_min_stops(self.setup.circuit, self.setup.season)) - i
        key = (self.windows(scen), k, c, life_k, min(k - s_i, self.setup.min_stint), used,
               tuple((cc, tuple(v)) for cc, v in left.items()), stops_left, min_left)
        if key in memo:
            return memo[key]
        row0 = self._row(c, life_k, k, k - s_i, scen)
        best = np.inf
        for n in range(max(0, min_left), min(stops_left, MAX_REACTION_STOPS) + 1):
            for tail in itertools.product(self.compounds, repeat=n):
                if len(used | set(tail)) < 2:
                    continue
                avail = {cc: list(v) for cc, v in left.items()}
                ok, aged = True, []
                for cc in tail:
                    if not avail[cc]:
                        ok = False
                        break
                    aged.append((cc, avail[cc].pop(0)))
                if not ok:
                    continue
                res = self._solve(k, row0, aged, scen)
                if res is not None:
                    best = min(best, res[0])
        memo[key] = best
        return best

    def live_options(self, driven: Strategy, lap: int, windows=(), sc_model=None, sc_scale: float = 1.0,
                     rows: int = 30) -> pd.DataFrame:
        """Live re-planning (Rust engine): options for the rest of the race from ``lap`` (the
        next lap to be driven) given the race so far (``driven``: stints driven, the current
        one containing ``lap``) and current neutralisation ``windows`` ((start, end, pit
        factor), ...). Ranked by expected time over safety cars still to come (if
        ``sc_model``), else by time. Columns: label, plan, next_stops, gap, green, p_best."""
        from . import core
        if not core.available():
            raise RuntimeError("live re-planning needs the Rust engine (core/f1core-py)")
        race, grid = core.race_input(self, sc_model, sc_scale=sc_scale, use_sc=sc_model is not None, rows=rows)
        out = core.call("live", race, grid, lap=int(lap), windows=[list(w) for w in windows],
                        plan={"stints": [list(x) for x in driven.stints], "ages": list(driven.ages or [0] * len(driven.stints))})
        recs = []
        for o in out.get("options", []):
            if o.get("time") is None or o.get("gap") is None:   # infeasible remainder
                continue
            p = _plan({**o, "time": o["time"]})
            recs.append({"label": p.label, "strategy": p.name, "plan": p, "next_stops": o["next_stops"],
                         "gap": o["gap"], "green": o["green"], "p_best": o["p_best"]})
        return pd.DataFrame(recs)

    def replan(self, plan: Strategy, scen: dict | None) -> Strategy:
        """The full strategy actually driven: ``plan`` until the first neutralisation of
        ``scen``, then the best reaction (same search as :meth:`_remainder`)."""
        win = self.windows(scen)
        if not win:
            return plan
        if _use_engine():
            from . import core
            race, grid = core.race_input(self, use_sc=False)
            return _plan(core.call("replan", race, grid, windows=[list(w) for w in win],
                                   plan={"stints": [list(x) for x in plan.stints], "ages": list(plan.ages)}))
        k = min(w[0] for w in win)
        i = next(j for j, (_, s, e) in enumerate(plan.stints) if s <= k <= e)
        c, s_i, _ = plan.stints[i]
        ages = plan.ages or [0] * len(plan.stints)
        life_k = ages[i] + (k - s_i) + 1
        used = {cc for cc, _, _ in plan.stints[:i + 1]}
        left = {cc: list(self.inv.ages(cc)) for cc in self.compounds}
        for j, (cc, _, _) in enumerate(plan.stints[:i + 1]):
            a = ages[j] - (self.first_extra if j == 0 else 0)
            if a in left[cc]:
                left[cc].remove(a)
            elif left[cc]:
                left[cc].pop(0)
        stops_left = self.setup.max_stops - i
        min_left = max(self.setup.min_stops, mandatory_min_stops(self.setup.circuit, self.setup.season)) - i
        row0 = self._row(c, life_k, k, k - s_i, scen)
        best, best_res, best_aged = np.inf, None, None
        for n in range(max(0, min_left), min(stops_left, MAX_REACTION_STOPS) + 1):
            for tail in itertools.product(self.compounds, repeat=n):
                if len(used | set(tail)) < 2:
                    continue
                if any(tail.count(cc) > len(left[cc]) for cc in set(tail)):
                    continue
                avail = {cc: list(v) for cc, v in left.items()}
                aged = [(cc, avail[cc].pop(0)) for cc in tail]
                res = self._solve(k, row0, aged, scen)
                if res is not None and res[0] < best:
                    best, best_res, best_aged = res[0], res, aged
        if best_res is None:
            return Strategy(plan.stints, self.evaluate(plan.lengths, plan.ages or None, scen).time, list(plan.ages))  # no reaction possible: same plan, timed under the scenario
        segs = best_res[1]
        stints = list(plan.stints[:i]) + [(c, s_i, segs[0][2])] + [tuple(x) for x in segs[1:]]
        new_ages = list(ages[:i + 1]) + [a for _, a in best_aged]
        prefix = self.evaluate([(cc, e - s + 1) for cc, s, e in stints], new_ages, scen).time
        return Strategy(stints, prefix, new_ages)

    def _candidate_plans(self, green: list[Strategy], n_seq: int, spread: int, step: int) -> list[Strategy]:
        """Green-optimal plan per sequence for the best ``n_seq`` sequences, plus variants
        with the first stop moved ±``spread`` laps (rest re-optimised)."""
        plans, seen = [], set()
        for st in green[:n_seq]:
            seq = tuple(c for c, _, _ in st.stints)
            for d in range(-spread, spread + 1, step):
                fe = st.stints[0][2] + d
                if d and not 1 <= fe < self.N:
                    continue
                p = st if d == 0 else self.best_for_sequence(seq, first_end=fe)
                if p is None:
                    continue
                key = (tuple(p.stints), tuple(p.ages))
                if key not in seen:
                    seen.add(key)
                    plans.append(p)
        return plans

    def expected(self, plans: list[Strategy], scenarios: list[dict]) -> np.ndarray:
        """Race time of each plan in each scenario (plans × scenarios)."""
        T = np.zeros((len(plans), len(scenarios)))
        memo: dict = {}
        prefix = []
        # re-scored with this optimiser's model (plans may come from another model)
        green = [self.evaluate(p.lengths, p.ages).time for p in plans]
        for p in plans:
            tr = self.lap_trace(p)
            cum = np.r_[0.0, np.cumsum(tr["Delta"].to_numpy())]
            pits = np.zeros(self.N + 2)
            for e in p.pit_laps:
                pits[e] += self.setup.pit_loss
            prefix.append(cum + np.r_[0.0, np.cumsum(pits[1:self.N + 1])])
        for j, sc in enumerate(scenarios):
            win = self.windows(sc)
            for i, p in enumerate(plans):
                if not win:
                    T[i, j] = green[i]
                    continue
                k = min(w[0] for w in win)     # the plan is followed until the first event
                T[i, j] = prefix[i][k - 1] + self._remainder(k, p, sc, memo)
        return T

    def hindsight_best(self, scen: dict | None) -> Strategy | None:
        """Best strategy knowing the neutralisations in advance (the evaluation's yardstick)."""
        if _use_engine():
            from . import core
            race, grid = core.race_input(self, use_sc=False)
            out = core.call("hindsight", race, grid, windows=[list(w) for w in self.windows(scen)])
            return _plan(out) if out else None
        best = None
        for seq in self.sequences():
            for ages in self._assignments(seq):
                a0 = ages[0] + self.first_extra
                res = self._solve(1, self._row(seq[0], a0 + 1, 1, 0, scen), list(zip(seq[1:], ages[1:])), scen)
                if res is not None and (best is None or res[0] < best.time):
                    cost, segs = res
                    best = Strategy([(seq[0], 1, segs[0][2])] + segs[1:], cost, [a0] + list(ages[1:]))
        return best

    def optimise(self, sc_model=None, sc_scale: float = 1.0, n_seq: int = 12, spread: int = 8,
                 step: int = 2) -> pd.DataFrame:
        """Ranked strategies. With ``sc_model``: by expected time over SC/VSC/red-flag
        scenarios (columns ``expected``, ``green``, ``p_best``)."""
        if _use_engine():
            return self._optimise_engine(sc_model, sc_scale, n_seq, spread, step)
        return self._optimise_py(sc_model, sc_scale, n_seq, spread, step)

    def _optimise_engine(self, sc_model, sc_scale, n_seq, spread, step) -> pd.DataFrame:
        from . import core
        race, grid = core.race_input(self, sc_model, sc_scale=sc_scale, use_sc=sc_model is not None,
                                     n_seq=n_seq, spread=spread, step=step)
        out = core.call("optimise", race, grid)
        if not out["ranked"]:
            return pd.DataFrame()
        rows = []
        for r in out["ranked"]:
            p = _plan({**r, "time": r["green"]})
            row = {"strategy": p.name, "label": p.label, "stops": p.stops, "pit_laps": p.pit_laps,
                   "stints": p.stints, "ages": p.ages, "time": float(r["time"]), "plan": p}
            if sc_model is not None:
                row.update({"green": float(r["green"]), "p_best": float(r["p_best"]),
                            "scenario_times": np.asarray(r["scenario_times"], float)})
            rows.append(row)
        df = pd.DataFrame(rows)
        df["gap"] = df["time"] - df["time"].iloc[0]
        if sc_model is not None:
            df["green_gap"] = df["green"] - float(out["green"][0]["time"])
            kinds = {0: "GREEN", 1: "SC", 2: "VSC", 3: "RED"}
            df.attrs["scenarios"] = [{"kind": kinds[k], "start": None if k == 0 else st, "end": None if k == 0 else en,
                                      "pit_factor": pf, "weight": w} for k, st, en, pf, w in out["scenarios"]]
        df["race_time"] = [self.absolute_time(t) for t in df["time"]]
        return df

    def _optimise_py(self, sc_model=None, sc_scale: float = 1.0, n_seq: int = 12, spread: int = 8,
                     step: int = 2) -> pd.DataFrame:
        green = self.green_strategies()
        if not green:
            return pd.DataFrame()
        if sc_model is None:
            best = green[0].time
            return pd.DataFrame([{
                "strategy": r.name, "label": r.label, "stops": r.stops, "pit_laps": r.pit_laps,
                "stints": r.stints, "ages": r.ages, "time": r.time, "gap": r.time - best,
                "race_time": self.absolute_time(r.time), "plan": r,
            } for r in green])
        scen = sc_model.scenarios(self.setup.circuit, self.N, scale=sc_scale)
        plans = self._candidate_plans(green, n_seq, spread, step)
        T = self.expected(plans, scen)
        w = np.array([s["weight"] for s in scen])
        exp = T @ w / w.sum()
        winner = T.argmin(axis=0)
        p_best = np.array([w[winner == i].sum() for i in range(len(plans))]) / w.sum()
        df = pd.DataFrame([{
            "strategy": p.name, "label": p.label, "stops": p.stops, "pit_laps": p.pit_laps,
            "stints": p.stints, "ages": p.ages, "time": float(e), "green": p.time,
            "p_best": float(pb), "plan": p, "scenario_times": T[i],
        } for i, (p, e, pb) in enumerate(zip(plans, exp, p_best))])
        df = df.sort_values("time").reset_index(drop=True)
        df["gap"] = df["time"] - df["time"].iloc[0]
        df["green_gap"] = df["green"] - green[0].time
        df["race_time"] = [self.absolute_time(t) for t in df["time"]]
        df.attrs["scenarios"] = scen
        return df

    # ------------------------------------------------------------------ inspection
    def evaluate(self, stints: list[tuple[str, int]], ages: list[int] | None = None,
                 scen: dict | None = None) -> Strategy:
        """Score a hand-written strategy [(compound, n_laps), ...] (optionally with set
        ages per stint and under a neutralisation scenario, no re-planning)."""
        if sum(n for _, n in stints) != self.N:
            raise ValueError(f"stint laps sum to {sum(n for _, n in stints)}, race has {self.N}")
        if ages is None:
            ages = [self.first_extra] + [0] * (len(stints) - 1)
        pit = self._pitvec(scen)
        lap, total, spans = 1, 0.0, []
        for i, ((c, n), a) in enumerate(zip(stints, ages)):
            g = self._g(c, scen)
            total += float(np.sum(g[np.arange(lap, lap + n), np.arange(a + 1, a + 1 + n)]))
            spans.append((c, lap, lap + n - 1))
            lap += n
            if i < len(stints) - 1:
                total += pit[lap - 1]
        return Strategy(spans, total, list(ages))

    def lap_trace(self, strategy: Strategy) -> pd.DataFrame:
        """Predicted per-lap times for a strategy (fuel effect added back)."""
        rows = []
        fuel0 = start_fuel_kg(self.setup.season)
        base = self.setup.base_lap_time or 0.0
        ages = strategy.ages or [self.first_extra] + [0] * (len(strategy.stints) - 1)
        for i, ((c, s, e), a) in enumerate(zip(strategy.stints, ages)):
            for lap in range(s, e + 1):
                life = a + lap - s + 1
                fuel = fuel0 * (1 - (lap - 1) / self.N)
                delta = self.grid[c][lap, life]
                rows.append({"LapNumber": lap, "Compound": c, "TyreLife": life, "Delta": delta,
                             "FuelEffect": fuel * FUEL_EFFECT_S_PER_KG,
                             "LapTime": base + delta + fuel * FUEL_EFFECT_S_PER_KG,
                             "PitAfter": lap == e and i < len(strategy.stints) - 1})
        return pd.DataFrame(rows)

    def one_stop_curve(self, first: str, second: str, ages: tuple[int, int] | None = None) -> pd.DataFrame:
        """Total time vs pit lap for a one-stop (shows how flat the optimum is)."""
        if ages is None:
            a = self._assignments((first, second))
            if not a:
                return pd.DataFrame(columns=["pit_lap", "time"])
            ages = a[0]
        c1 = self._costs(first, ages[0] + self.first_extra)
        c2 = self._costs(second, ages[1])
        return pd.DataFrame([{"pit_lap": p, "time": c1[1, p] + c2[p + 1, self.N] + self.setup.pit_loss}
                             for p in range(1, self.N)])

    def compound_curves(self, lap: int | None = None) -> pd.DataFrame:
        """Predicted delta vs tyre life per compound at a given race lap (default: mid-race)."""
        lap = lap or self.N // 2
        return pd.DataFrame([{"Compound": c, "TyreLife": life, "Delta": self.grid[c][lap, life]}
                             for c in self.compounds
                             for life in range(1, min(self.limits[c], self.L - 1) + 1)])

    def absolute_time(self, rel_time: float) -> float | None:
        if self.setup.base_lap_time is None:
            return None
        fuel0 = start_fuel_kg(self.setup.season)
        fuel_total = sum(fuel0 * (1 - (lap - 1) / self.N) for lap in range(1, self.N + 1)) * FUEL_EFFECT_S_PER_KG
        return self.setup.base_lap_time * self.N + fuel_total + rel_time


def by_sequence(ranked: pd.DataFrame, window_s: float = 1.0) -> pd.DataFrame:
    """One row per strategy (sequence + set ages): its best plan, the range of first-stop
    laps within ``window_s`` of that best, and the summed probability of being best."""
    rows = []
    for label, g in ranked.groupby("label", sort=False):
        top = g.iloc[0]
        near = g[g["time"] <= top["time"] + window_s]
        first = [pl[0] for pl in near["pit_laps"] if pl]
        row = top.to_dict()
        row["window"] = f"{min(first)}-{max(first)}" if first else ""
        if "p_best" in g:
            row["p_best"] = float(g["p_best"].sum())
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)
