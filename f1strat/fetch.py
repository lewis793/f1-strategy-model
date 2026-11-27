"""Download (and cache) every finished race of the given seasons from OpenF1."""

from __future__ import annotations

from . import openf1


def finished_races(seasons) -> list[dict]:
    return finished_sessions(seasons, "Race")


def finished_sessions(seasons, name: str) -> list[dict]:
    out = []
    for year in seasons:
        for s in openf1.sessions(year, name):
            if openf1.session_is_finished(s):
                out.append(s)
    out.sort(key=lambda s: s["date_start"])
    return out


def fetch_seasons(seasons, verbose: bool = True) -> list[dict]:
    races = finished_races(seasons)
    for i, s in enumerate(races, 1):
        openf1.session_data(s["session_key"])
        if verbose:
            print(f"[{i}/{len(races)}] {s['year']} {s['circuit_short_name']} "
                  f"(session {s['session_key']})", flush=True)
    return races


def fetch_extra(seasons, verbose: bool = True) -> None:
    """Sprints, practice sessions, weekend stints/qualifying and per-lap gaps."""
    from .dataset import session_gaps, _to_ts
    from .tyres import driver_inventories, weekend_sessions
    from .weekend import PRACTICE_ENDPOINTS, practice_sessions
    import pandas as pd

    def gaps(sk):
        laps = pd.DataFrame(openf1.cached_get("laps", {"session_key": sk}, str(sk)))
        if laps.empty:
            return
        laps["date_start"] = _to_ts(laps["date_start"])
        session_gaps(sk, laps)

    races = finished_races(seasons)
    sprints = finished_sessions(seasons, "Sprint")
    for i, s in enumerate(sprints, 1):
        openf1.session_data(s["session_key"])
        gaps(s["session_key"])
        if verbose:
            print(f"[sprint {i}/{len(sprints)}] {s['year']} {s['circuit_short_name']}", flush=True)
    for i, r in enumerate(races, 1):
        gaps(r["session_key"])
        openf1.cached_get("session_result", {"session_key": r["session_key"]}, f"result_{r['session_key']}")
        for ps in practice_sessions(r):
            openf1.session_data(ps["session_key"], PRACTICE_ENDPOINTS)
        driver_inventories(r)
        for q in weekend_sessions(r):
            if q["session_name"] == "Qualifying":
                openf1.cached_get("laps", {"session_key": q["session_key"]}, str(q["session_key"]))
        if verbose:
            print(f"[weekend {i}/{len(races)}] {r['year']} {r['circuit_short_name']}", flush=True)
