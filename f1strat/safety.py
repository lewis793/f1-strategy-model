"""Safety car / VSC / red flag risk.

A strategy that is fastest in a green race can be a poor bet if a safety car is
likely: pitting under SC costs roughly half a normal stop, so plans that keep the
option open (a longer first stint on a durable compound) gain value. This module
estimates, per circuit:

* the probability of a neutralisation starting on each lap, by kind (SC, VSC, red),
  as a lap-1 "start incident" probability plus a per-lap hazard afterwards, each shrunk
  towards the all-circuit average (empirical Bayes, ``PRIOR_LAPS``). The hazard after lap 1
  varies through the race by a shape shared by all circuits and kinds (``phase``): the
  laps right after the start are ~2-3x riskier than mid-race;
* how long each kind lasts (laps, median over history);
* how much cheaper a pit stop is under each kind, measured from stops made under
  neutralisation versus the field's lap times on the same laps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import openf1

KINDS = ("SC", "VSC", "RED")
PRIOR_LAPS = 150.0        # shrinkage strength for per-lap hazards (≈ 2.5 races)
PRIOR_STARTS = 3.0        # shrinkage strength for lap-1 incident probability (races)
DEFAULT_PIT_FACTOR = {"SC": 0.5, "VSC": 0.65, "RED": 0.0}
DEFAULT_DURATION = {"SC": 4, "VSC": 2, "RED": 2}
MAX_DURATION = {"SC": 10, "VSC": 6, "RED": 6}
# Race-phase shape of the hazard after lap 1: upper edges of race progress (lap-1)/N, and
# a multiplier per bin estimated from all races, shrunk towards 1 with PRIOR_PHASE events.
# Two levels: the first 5% of the race after lap 1 (laps 2-4: incidents from the start,
# cold tyres, a bunched field) vs the rest. Finer bins (mid-race pit windows, late race)
# looked like structure in-sample but were noise on held-out races (2025-26 calibration).
PHASE_EDGES = [0.05, 1.0001]
PRIOR_PHASE = 1.0


def phase_index(prog: np.ndarray, edges: list[float]) -> np.ndarray:
    """Bin of each race-progress value (first upper edge it is below; last bin otherwise)."""
    return np.minimum(np.searchsorted(np.asarray(edges), prog, side="right"), len(edges) - 1)


def race_events(session_key: int, total_laps: int) -> list[dict]:
    """Neutralisations in one race: [{kind, start, end}] in laps (inclusive)."""
    rc = openf1.cached_get("race_control", {"session_key": session_key}, str(session_key))
    rc = sorted(rc, key=lambda m: m["date"])
    events, open_ev = [], {}
    for m in rc:
        msg = (m.get("message") or "").upper()
        lap = m.get("lap_number")
        if lap is None:
            continue
        lap = int(lap)
        if m.get("flag") == "RED" or msg.startswith("RED FLAG"):
            if "RED" not in open_ev:
                open_ev["RED"] = {"kind": "RED", "start": lap}
        elif "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            open_ev.setdefault("VSC", {"kind": "VSC", "start": lap})
        elif "VIRTUAL SAFETY CAR ENDING" in msg or "VSC ENDING" in msg:
            ev = open_ev.pop("VSC", None)
            if ev:
                events.append({**ev, "end": lap})
        elif "SAFETY CAR DEPLOYED" in msg:
            if "RED" in open_ev:          # restart behind the SC after a red flag: same event
                continue
            open_ev.setdefault("SC", {"kind": "SC", "start": lap})
        elif "SAFETY CAR IN THIS LAP" in msg:
            ev = open_ev.pop("RED", None) or open_ev.pop("SC", None)
            if ev:
                events.append({**ev, "end": lap})
        elif (m.get("flag") == "GREEN" or "RESUME" in msg) and "RED" in open_ev:
            ev = open_ev.pop("RED")
            events.append({**ev, "end": max(lap, ev["start"])})
    for ev in open_ev.values():          # never closed (race ended under SC/red)
        events.append({**ev, "end": total_laps})
    for ev in events:
        # an unmatched end message would otherwise stretch an event over the race
        end = min(max(ev["end"], ev["start"]), ev["start"] + MAX_DURATION[ev["kind"]] - 1)
        ev["end"] = int(min(end, total_laps))
    return sorted(events, key=lambda e: e["start"])


def events_table(laps: pd.DataFrame) -> pd.DataFrame:
    races = laps.groupby("SessionKey").agg(Season=("Season", "first"), Circuit=("Circuit", "first"),
                                           TotalLaps=("TotalLaps", "first"))
    rows = []
    for sk, r in races.iterrows():
        for ev in race_events(int(sk), int(r["TotalLaps"])):
            rows.append({"SessionKey": sk, "Season": r["Season"], "Circuit": r["Circuit"],
                         "TotalLaps": r["TotalLaps"], **ev})
    return pd.DataFrame(rows, columns=["SessionKey", "Season", "Circuit", "TotalLaps", "kind", "start", "end"])


def neutral_laps(events: pd.DataFrame, session_key) -> dict[int, str]:
    """lap -> kind for one race."""
    out = {}
    for ev in events[events["SessionKey"] == session_key].itertuples(index=False):
        for lap in range(int(ev.start), int(ev.end) + 1):
            out.setdefault(lap, ev.kind)
    return out


def pit_factors(laps: pd.DataFrame, events: pd.DataFrame, pit_losses: pd.DataFrame) -> dict:
    """Pit loss under each kind as a fraction of the circuit's green-flag pit loss.

    Loss for a stop under neutralisation = in-lap + out-lap − the median in+out of
    cars that did not pit on those same two laps (they ran the same neutralised laps).
    """
    green = pit_losses.groupby("SessionKey")["PitLoss"].median()
    ratios = {k: [] for k in KINDS}
    for sk, race in laps.groupby("SessionKey"):
        if sk not in green.index:
            continue
        nl = neutral_laps(events, sk)
        if not nl:
            continue
        t = race.pivot_table(index="DriverNumber", columns="LapNumber", values="LapTime")
        pit_in = race[race["IsPitInLap"]][["DriverNumber", "LapNumber"]]
        pitted = set(zip(pit_in["DriverNumber"], pit_in["LapNumber"]))
        for drv, lap in pitted:
            kind = nl.get(lap)
            if kind is None or lap + 1 not in t.columns or kind == "RED" or drv not in t.index:
                continue
            others = [d for d in t.index if (d, lap) not in pitted and (d, lap - 1) not in pitted
                      and (d, lap + 1) not in pitted]
            ref = (t.loc[others, lap] + t.loc[others, lap + 1]).dropna()
            ref = ref.median() if len(ref) >= 3 else np.nan
            mine = t.loc[drv, lap] + t.loc[drv, lap + 1]
            if pd.notna(ref) and pd.notna(mine):
                ratios[kind].append((mine - ref) / green[sk])
    out = dict(DEFAULT_PIT_FACTOR)
    for k, r in ratios.items():
        r = np.array(r)
        r = r[(r > -0.2) & (r < 1.5)]
        if len(r) >= 15:
            out[k] = float(np.clip(np.median(r), 0.0, 1.0))
    return out


def phase_shape(races: pd.DataFrame, events: pd.DataFrame, edges: list[float],
                prior: float = PRIOR_PHASE) -> list[float]:
    """Hazard multiplier per race-progress bin (all kinds and circuits pooled): events
    starting in the bin over exposure (laps 2..N), relative to the overall rate, shrunk
    towards 1. Normalised so the expected number of events per race is unchanged."""
    exp = np.zeros(len(edges))
    for n in races["TotalLaps"].astype(int):
        exp += np.bincount(phase_index((np.arange(2, n + 1) - 1) / n, edges), minlength=len(edges))
    run = events[events["start"] >= 2].merge(races["TotalLaps"], left_on="SessionKey", right_index=True,
                                             suffixes=("_ev", ""))
    cnt = np.bincount(phase_index((run["start"].to_numpy() - 1) / run["TotalLaps"].to_numpy(), edges),
                      minlength=len(edges)).astype(float)
    if exp.sum() == 0 or cnt.sum() == 0:
        return [1.0] * len(edges)
    base = cnt.sum() / exp.sum()
    m = (cnt + prior) / (exp * base + prior)
    m /= (m * exp).sum() / exp.sum()
    return [float(x) for x in m]


@dataclass
class SCModel:
    hazard: dict = field(default_factory=dict)      # circuit -> kind -> per-lap hazard (lap ≥ 2)
    start: dict = field(default_factory=dict)       # circuit -> kind -> lap-1 probability
    global_hazard: dict = field(default_factory=dict)
    global_start: dict = field(default_factory=dict)
    duration: dict = field(default_factory=lambda: dict(DEFAULT_DURATION))
    pit_factor: dict = field(default_factory=lambda: dict(DEFAULT_PIT_FACTOR))
    history: dict = field(default_factory=dict)     # circuit -> races observed
    phase_edges: list = field(default_factory=list)  # race-progress bin upper edges ([] = constant hazard)
    phase: list = field(default_factory=list)        # hazard multiplier per bin (mean 1 over exposure)

    @classmethod
    def fit(cls, laps: pd.DataFrame, events: pd.DataFrame, pit_losses: pd.DataFrame | None = None,
            phase: bool = True) -> "SCModel":
        races = laps.groupby("SessionKey").agg(Circuit=("Circuit", "first"), TotalLaps=("TotalLaps", "first"))
        ev = events[events["SessionKey"].isin(races.index)]
        m = cls()
        if phase:
            m.phase_edges, m.phase = list(PHASE_EDGES), phase_shape(races, ev, PHASE_EDGES)
        exposure_all = float((races["TotalLaps"] - 1).sum())
        for k in KINDS:
            e = ev[ev["kind"] == k]
            m.global_hazard[k] = float((e["start"] >= 2).sum() / exposure_all)
            m.global_start[k] = float((e["start"] <= 1).sum() / len(races))
            if len(e) >= 5:
                m.duration[k] = int(max(1, np.median(e["end"] - e["start"] + 1)))
        for circ, rr in races.groupby("Circuit"):
            exp_c = float((rr["TotalLaps"] - 1).sum())
            m.hazard[circ], m.start[circ] = {}, {}
            m.history[circ] = int(len(rr))
            for k in KINDS:
                e = ev[(ev["Circuit"] == circ) & (ev["kind"] == k)]
                n_run = int((e["start"] >= 2).sum())
                n_start = int((e["start"] <= 1).sum())
                m.hazard[circ][k] = (n_run + PRIOR_LAPS * m.global_hazard[k]) / (exp_c + PRIOR_LAPS)
                m.start[circ][k] = (n_start + PRIOR_STARTS * m.global_start[k]) / (len(rr) + PRIOR_STARTS)
        if pit_losses is not None and not pit_losses.empty:
            m.pit_factor = pit_factors(laps, events, pit_losses)
        return m

    def lap_hazard(self, circuit: str, total_laps: int, scale: float = 1.0) -> dict[str, np.ndarray]:
        """kind -> array h[1..N] (index 0 unused): P(event of kind starts on lap | none yet)."""
        hz = self.hazard.get(circuit, self.global_hazard)
        st = self.start.get(circuit, self.global_start)
        out = {}
        mult = self.phase_multiplier(total_laps)
        for k in KINDS:
            h = np.zeros(total_laps + 1)
            h[1] = st.get(k, 0.0)
            h[2:] = hz.get(k, 0.0) * mult[2:]
            out[k] = np.clip(h * scale, 0, 0.5)
        return out

    def phase_multiplier(self, total_laps: int) -> np.ndarray:
        """m[0..N]: race-phase multiplier of the hazard on each lap (1 where not modelled)."""
        m = np.ones(total_laps + 1)
        if self.phase:
            laps_ = np.arange(2, total_laps + 1)
            m[2:] = np.asarray(self.phase, float)[phase_index((laps_ - 1) / total_laps, self.phase_edges)]
        return m

    def p_any(self, circuit: str, total_laps: int, scale: float = 1.0) -> float:
        h = sum(self.lap_hazard(circuit, total_laps, scale).values())
        return float(1 - np.prod(1 - h[1:]))

    def scenarios(self, circuit: str, total_laps: int, bucket: int = 2, scale: float = 1.0) -> list[dict]:
        """First-neutralisation scenarios with probabilities (at most one event is modelled;
        a second one is rare enough to ignore). Laps are grouped in ``bucket``-lap bins."""
        hz = self.lap_hazard(circuit, total_laps, scale)
        total = sum(hz.values())
        surv = np.cumprod(np.r_[1.0, 1 - total[1:]])          # surv[j] = P(no event in laps 1..j)
        out = []
        for k in KINDS:
            for b0 in range(1, total_laps, bucket):
                laps_ = range(b0, min(b0 + bucket, total_laps))
                w = float(sum(hz[k][j] * surv[j - 1] for j in laps_))
                if w <= 1e-6:
                    continue
                d = self.duration.get(k, 3)
                out.append({"kind": k, "start": b0, "end": min(b0 + d - 1, total_laps),
                            "pit_factor": self.pit_factor.get(k, 0.5), "weight": w})
        none = 1.0 - sum(s["weight"] for s in out)
        return [{"kind": "GREEN", "start": None, "end": None, "pit_factor": 1.0, "weight": none}] + out

    def summary(self, circuit: str, total_laps: int) -> dict:
        hz = self.lap_hazard(circuit, total_laps)
        return {"races_observed": self.history.get(circuit, 0),
                "p_any": self.p_any(circuit, total_laps),
                **{f"p_{k}": float(1 - np.prod(1 - hz[k][1:])) for k in KINDS},
                "duration": self.duration, "pit_factor": self.pit_factor}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SCModel":
        return cls(**json.loads(path.read_text(encoding="utf-8")))
