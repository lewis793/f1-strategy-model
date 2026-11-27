"""Tyre-set inventory: which sets a driver has left for the race, and how used they are.

The strategy model used to assume an unlimited supply of new tyres. In reality a
driver arrives on Sunday with a fixed allocation, part of it already used in
practice and qualifying. Front-runners have usually burnt their new softs in
qualifying, so any soft stint in the race is on a set with ~3 laps on it (an out-lap,
a push lap and an in-lap). That is a large part of why winners rarely start on softs.

``driver_inventories`` reconstructs each driver's sets from the OpenF1 stints of every
session before the race. A stint with ``tyre_age_at_start == 0`` is a new set; a stint
with age > 0 continues the existing set of that compound whose age matches best. Sets
never seen are still new. (Sets returned to Pirelli after practice are the most-used
ones, and the optimiser only ever takes the freshest sets, so returns are ignored.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import openf1
from .config import DRY_COMPOUNDS

# Dry sets per driver per weekend (Pirelli standard allocation).
ALLOCATION = {"SOFT": 8, "MEDIUM": 3, "HARD": 2}
SPRINT_ALLOCATION = {"SOFT": 6, "MEDIUM": 4, "HARD": 2}
PRE_RACE_SESSIONS = ("Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying",
                     "Sprint Shootout", "Sprint", "Qualifying")


@dataclass
class Inventory:
    """Sets available for the race: compound -> list of ages (laps already done)."""
    sets: dict = field(default_factory=dict)

    @classmethod
    def unlimited(cls, n: int = 4) -> "Inventory":
        return cls({c: [0] * n for c in DRY_COMPOUNDS})

    @classmethod
    def typical(cls, front_runner: bool = True) -> "Inventory":
        """A typical race-day inventory when the weekend's data is unavailable.

        Front-runners spend their new softs in Q3; drivers knocked out earlier keep
        more new sets. (Medians over 2023–26 reconstructed inventories.)"""
        if front_runner:
            return cls({"SOFT": [3, 3, 3, 6], "MEDIUM": [0, 0, 4], "HARD": [0, 0]})
        return cls({"SOFT": [0, 3, 3, 6], "MEDIUM": [0, 0, 3], "HARD": [0, 0]})

    def ages(self, compound: str) -> list[int]:
        return sorted(self.sets.get(compound, []))

    def count(self, compound: str) -> int:
        return len(self.sets.get(compound, []))

    def compounds(self) -> tuple:
        return tuple(c for c in DRY_COMPOUNDS if self.count(c) > 0)

    def freshest(self, compound: str, k: int) -> list[int]:
        return self.ages(compound)[:k]

    def describe(self) -> str:
        parts = []
        for c in DRY_COMPOUNDS:
            ages = self.ages(c)
            new = sum(a == 0 for a in ages)
            used = [a for a in ages if a > 0]
            parts.append(f"{c[0]}: {new} new" + (f" + used {used}" if used else ""))
        return ", ".join(parts)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"Compound": c, "Age": a} for c in DRY_COMPOUNDS for a in self.ages(c)])

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "Inventory":
        sets: dict = {}
        for r in df.dropna(subset=["Compound", "Age"]).itertuples(index=False):
            if r.Compound in DRY_COMPOUNDS:
                sets.setdefault(r.Compound, []).append(int(r.Age))
        return cls(sets)


def weekend_sessions(race_session: dict) -> list[dict]:
    ss = openf1.cached_get("sessions", {"meeting_key": race_session["meeting_key"]},
                           f"meeting_{race_session['meeting_key']}")
    pre = [s for s in ss if s["session_name"] in PRE_RACE_SESSIONS
           and s["date_start"] < race_session["date_start"] and openf1.session_is_finished(s)]
    return sorted(pre, key=lambda s: s["date_start"])


def _track_sets(stints: pd.DataFrame, sets: dict) -> None:
    """Update ``sets`` (driver -> list[[compound, age]]) with one session's stints."""
    if stints.empty:
        return
    stints = stints.sort_values(["driver_number", "stint_number"])
    for st in stints.itertuples(index=False):
        if st.compound not in DRY_COMPOUNDS or pd.isna(st.lap_start):
            continue
        end = st.lap_end if pd.notna(st.lap_end) else st.lap_start
        n = int(end) - int(st.lap_start) + 1
        a0 = int(st.tyre_age_at_start) if pd.notna(st.tyre_age_at_start) else 0
        mine = sets.setdefault(int(st.driver_number), [])
        if a0 > 0:
            cands = [s for s in mine if s[0] == st.compound and abs(s[1] - a0) <= 3]
            if cands:
                best = min(cands, key=lambda s: abs(s[1] - a0))
                best[1] = a0 + n
                continue
        mine.append([st.compound, a0 + n])


def driver_inventories(race_session: dict) -> dict[int, Inventory]:
    """Race-start inventory per driver number, reconstructed from the weekend's sessions."""
    pre = weekend_sessions(race_session)
    sprint = any(s["session_name"] == "Sprint" for s in pre)
    alloc = SPRINT_ALLOCATION if sprint else ALLOCATION
    sets: dict[int, list] = {}
    for s in pre:
        _track_sets(pd.DataFrame(openf1.cached_get("stints", {"session_key": s["session_key"]},
                                                   str(s["session_key"]))), sets)
    out = {}
    for drv, used in sets.items():
        inv = {}
        for c in DRY_COMPOUNDS:
            ages = [a for comp, a in used if comp == c]
            new = max(alloc[c] - len(ages), 0)
            inv[c] = sorted(ages + [0] * new)
        out[drv] = Inventory(inv)
    return out


def inventory_check(race: pd.DataFrame, inventories: dict[int, Inventory]) -> pd.DataFrame:
    """How well the reconstructed inventories explain the race's actual stints: for
    each race stint, was a set of that compound with (about) that age available?"""
    rows = []
    stints = race.dropna(subset=["Stint"]).groupby(["DriverNumber", "Stint"]).agg(
        c=("Compound", "first"), a0=("TyreAgeAtStart", "first")).reset_index()
    for st in stints.itertuples(index=False):
        if st.c not in DRY_COMPOUNDS or pd.isna(st.a0):
            continue
        inv = inventories.get(int(st.DriverNumber))
        if inv is None:
            continue
        ages = inv.ages(st.c)
        ok = any(abs(a - st.a0) <= 1 for a in ages)
        rows.append({"DriverNumber": st.DriverNumber, "Stint": st.Stint, "Compound": st.c,
                     "age": st.a0, "explained": ok})
    return pd.DataFrame(rows)
