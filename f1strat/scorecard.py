"""Team strategy scorecard: time each driver lost to strategy, race by race.

For every finisher of every dry race: the strategy they actually ran (stints, set ages,
including how they reacted to safety cars) is timed through the race's own tyre
behaviour (the model corrected on that race's laps) and the neutralisations that
happened, and compared with the best strategy in hindsight for *their* tyre sets.

The yardstick shares the model's view of the tyres and ignores track position, so the
absolute numbers are inflated (winners "lose" ~14 s, see the evaluation). The bias is
much the same for every car in a race, so the scorecard reports time lost **relative to
the field median** of that race: a team that is consistently below zero makes better
calls than the field, by this yardstick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS, team_key
from .evaluate import (ORACLE_PENALTY, actual_strategies, clean_dry, pit_loss_lookup, race_result,
                       realised_windows)
from .strategy import Optimiser, RaceSetup
from .tyres import Inventory, driver_inventories
from .weekend import CalibratedModel, fit_correction


def race_scorecard(race: pd.DataFrame, session: dict | None, model, sc, events, pits) -> pd.DataFrame:
    sk = race["SessionKey"].iloc[0]
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    N = int(race["TotalLaps"].iloc[0])
    oracle = CalibratedModel(model, fit_correction(model, race, penalty=ORACLE_PENALTY))
    wins = realised_windows(events, sk, sc)
    scen = {"windows": wins}
    pl = pit_loss_lookup(pits, circuit, season)
    temp = float(race["TrackTemp"].median())
    try:
        invs = driver_inventories(session) if session else {}
    except Exception:  # noqa: BLE001 - missing weekend data: fall back to typical sets
        invs = {}
    try:
        result = race_result(int(sk))
    except Exception:  # noqa: BLE001
        result = {}
    teams = race.groupby("Driver")["Team"].first()
    rows = []
    for _, a in actual_strategies(race).iterrows():
        if a["last_lap"] < N - 3 or any(c not in DRY_COMPOUNDS for c, _ in a["stints"]):
            continue
        lengths = [list(x) for x in a["stints"]]
        lengths[-1][1] += N - sum(n for _, n in lengths)          # lapped finishers
        if lengths[-1][1] < 1:
            continue
        inv = invs.get(int(a["DriverNumber"])) or Inventory.typical(True)
        try:
            opt = Optimiser(oracle, RaceSetup(circuit, season, N, pl, track_temp=temp, inventory=inv))
            act = opt.evaluate([tuple(x) for x in lengths], list(a["ages"]), scen)
            best = opt.hindsight_best(scen)
        except (ValueError, KeyError, IndexError):
            continue
        if best is None or not np.isfinite(act.time):
            continue
        rows.append({"SessionKey": sk, "Season": season, "Circuit": circuit, "Driver": a["Driver"],
                     "Team": team_key(teams.get(a["Driver"])), "TeamName": teams.get(a["Driver"]),
                     "pos": result.get(int(a["DriverNumber"])), "strategy": a["strategy"],
                     "pit_laps": ", ".join(map(str, a["pit_laps"])),
                     "best": best.label, "best_pit_laps": ", ".join(map(str, best.pit_laps)),
                     "lost": float(act.time - best.time), "neutralisations": len(wins)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["lost_vs_field"] = df["lost"] - df["lost"].median()
    return df


def build_scorecard(laps: pd.DataFrame, pits: pd.DataFrame, model, sc, events, sessions: dict,
                    verbose: bool = True) -> pd.DataFrame:
    out = []
    races = laps.groupby("SessionKey")
    for i, (sk, race) in enumerate(races, 1):
        if len(clean_dry(race)) < 200:
            continue
        df = race_scorecard(race, sessions.get(sk), model, sc, events, pits)
        if verbose:
            print(f"[{i}/{len(races)}] {race['Season'].iloc[0]} {race['Circuit'].iloc[0]}: {len(df)} drivers",
                  flush=True)
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def team_table(sc: pd.DataFrame, season: int | None = None) -> pd.DataFrame:
    d = sc if season is None else sc[sc["Season"] == season]
    t = d.groupby("Team").agg(races=("SessionKey", "nunique"), entries=("lost", "size"),
                              mean_vs_field=("lost_vs_field", "mean"), median_vs_field=("lost_vs_field", "median"),
                              best_call_share=("lost", lambda x: (x < 2.0).mean()),
                              mean_lost=("lost", "mean"))
    return t.sort_values("mean_vs_field")
