"""Build the lap-level training table from OpenF1 race sessions.

Every join here is keyed on ``session_key`` (and driver number), so a lap can only
ever pick up the compound/stint/weather of its own race. That was the core bug of the
original notebook (it joined compounds on year + driver + lap number, so every lap was
matched against the same lap number of every race in the season).

Output: one row per lap with raw and fuel-corrected times, tyre state, track
temperature and an ``IsClean`` flag plus the reason a lap was excluded, so the
filtering can be audited rather than silently applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import openf1
from .config import (
    CACHE_DIR,
    DRY_COMPOUNDS,
    FUEL_EFFECT_S_PER_KG,
    NEUTRALISED_FIELD_FACTOR,
    SC_TAIL_S,
    SLOW_LAP_FACTOR,
    start_fuel_kg,
    team_key,
)
from .fetch import finished_races


# --------------------------------------------------------------------------- helpers

def _to_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


def expand_stints(stints: pd.DataFrame, last_lap: pd.Series) -> pd.DataFrame:
    """Stints → one row per (driver_number, lap_number) with compound and tyre life.

    ``last_lap`` maps driver_number → final lap completed (used when lap_end is missing).
    TyreLife counts the current lap, so a brand new tyre is on TyreLife 1 on its first lap.
    """
    rows = []
    for st in stints.itertuples(index=False):
        if pd.isna(st.lap_start):
            continue
        start = int(st.lap_start)
        end = st.lap_end if pd.notna(st.lap_end) else last_lap.get(st.driver_number, start)
        end = int(end)
        age0 = int(st.tyre_age_at_start) if pd.notna(st.tyre_age_at_start) else 0
        for lap in range(start, end + 1):
            rows.append((st.driver_number, lap, st.compound, int(st.stint_number),
                         age0 + (lap - start) + 1, age0))
    out = pd.DataFrame(rows, columns=["driver_number", "lap_number", "Compound", "Stint",
                                      "TyreLife", "TyreAgeAtStart"])
    # Overlapping stint records occasionally appear; keep the later stint for a lap.
    return out.sort_values("Stint").drop_duplicates(["driver_number", "lap_number"], keep="last")


def neutralised_intervals(race_control: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Time windows under SC / VSC / red flag, from race-control messages."""
    if race_control.empty:
        return []
    rc = race_control.copy()
    rc["date"] = _to_ts(rc["date"])
    rc = rc.sort_values("date")
    msg = rc["message"].fillna("").str.upper()
    flag = rc.get("flag", pd.Series(index=rc.index, dtype=object)).fillna("").str.upper()

    is_start = msg.str.contains("SAFETY CAR DEPLOYED") | (flag == "RED")
    # SC "in this lap" → racing restarts roughly one lap later; VSC ending → almost immediately.
    tail = pd.Series(np.nan, index=rc.index)
    tail[msg.str.contains("SAFETY CAR IN THIS LAP")] = SC_TAIL_S
    tail[msg.str.contains("VIRTUAL SAFETY CAR ENDING|VSC ENDING", regex=True)] = 30.0
    tail[(flag == "GREEN") | msg.str.contains("RESUME")] = SC_TAIL_S
    ends = rc.loc[tail.notna(), "date"]
    tails = tail.dropna()

    intervals = []
    for t0 in rc.loc[is_start, "date"]:
        later = ends[ends > t0]
        if len(later):
            t1 = later.iloc[0] + pd.Timedelta(seconds=float(tails[later.index[0]]))
        else:
            t1 = t0 + pd.Timedelta(minutes=10)
        intervals.append((t0, t1))
    return intervals


# --------------------------------------------------------------------------- gaps / position

DERIVED_DIR = CACHE_DIR / "derived"
GAP_COLUMNS = ["driver_number", "lap_number", "IntervalAhead", "GapToLeader", "Position"]
SPRINT_FUEL_FRACTION = 0.37      # sprint fuel load as a fraction of a full race load


def session_gaps(session_key: int, laps: pd.DataFrame, fetch: bool = True) -> pd.DataFrame:
    """Per lap: gap to the car ahead and to the leader (s) and running position, all
    sampled at the end of the lap from OpenF1 ``intervals`` / ``position``.

    ``intervals`` is ~3 MB per race at 4 Hz, so only the per-lap reduction is cached
    (``cache/derived``). Lapped cars have no numeric interval (NaN)."""
    path = DERIVED_DIR / f"gaps_{session_key}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    empty = pd.DataFrame(columns=GAP_COLUMNS)
    if not fetch:
        return empty
    try:
        iv = pd.DataFrame(openf1.cached_get("intervals", {"session_key": session_key}, None))
        pos = pd.DataFrame(openf1.cached_get("position", {"session_key": session_key}, str(session_key)))
    except openf1.OpenF1Error:
        return empty
    ends = laps[["driver_number", "lap_number", "date_start", "lap_duration"]].dropna().copy()
    ends["t"] = ends["date_start"] + pd.to_timedelta(ends["lap_duration"], unit="s")
    ends = ends.sort_values("t")
    out = ends[["driver_number", "lap_number", "t"]].copy()
    if not iv.empty:
        iv["t"] = _to_ts(iv["date"])
        iv["IntervalAhead"] = pd.to_numeric(iv["interval"], errors="coerce")
        iv["GapToLeader"] = pd.to_numeric(iv["gap_to_leader"], errors="coerce")
        out = pd.merge_asof(out, iv.sort_values("t")[["t", "driver_number", "IntervalAhead", "GapToLeader"]],
                            on="t", by="driver_number", direction="backward", tolerance=pd.Timedelta("20s"))
    if not pos.empty:
        pos["t"] = _to_ts(pos["date"])
        out = pd.merge_asof(out, pos.sort_values("t")[["t", "driver_number", "position"]].rename(
            columns={"position": "Position"}), on="t", by="driver_number", direction="backward")
    for c in GAP_COLUMNS:
        if c not in out:
            out[c] = np.nan
    out = out[GAP_COLUMNS]
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------- per-session

def build_session_laps(session: dict, data: dict[str, list[dict]] | None = None,
                       fetch_gaps: bool = True) -> pd.DataFrame:
    """Lap table for one race (or sprint) session (all laps, with IsClean / ExcludeReason)."""
    key = session["session_key"]
    data = data or openf1.session_data(key)

    laps = pd.DataFrame(data["laps"])
    if laps.empty:
        return pd.DataFrame()
    laps = laps[["driver_number", "lap_number", "date_start", "lap_duration", "is_pit_out_lap",
                 "duration_sector_1", "duration_sector_2", "duration_sector_3"]].copy()
    laps["date_start"] = _to_ts(laps["date_start"])
    # Some laps (red flags, first laps) lack a start timestamp: rebuild from the previous lap.
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    for _ in range(3):
        missing = laps["date_start"].isna()
        if not missing.any():
            break
        prev_end = (laps.groupby("driver_number")["date_start"].shift(1)
                    + pd.to_timedelta(laps.groupby("driver_number")["lap_duration"].shift(1), unit="s"))
        laps.loc[missing, "date_start"] = prev_end[missing]
    laps = laps[laps["date_start"].notna()]
    total_laps = int(laps["lap_number"].max())

    # --- tyres
    stints = pd.DataFrame(data["stints"])
    last_lap = laps.groupby("driver_number")["lap_number"].max()
    tyre = expand_stints(stints, last_lap) if not stints.empty else pd.DataFrame(
        columns=["driver_number", "lap_number", "Compound", "Stint", "TyreLife", "TyreAgeAtStart"])
    laps = laps.merge(tyre, on=["driver_number", "lap_number"], how="left")

    # --- drivers / teams
    drivers = pd.DataFrame(data["drivers"])
    if not drivers.empty:
        drivers = drivers.drop_duplicates("driver_number")[["driver_number", "name_acronym", "team_name"]]
        laps = laps.merge(drivers, on="driver_number", how="left")
    else:
        laps["name_acronym"] = laps["driver_number"].astype(str)
        laps["team_name"] = None
    laps["Driver"] = laps["name_acronym"].fillna(laps["driver_number"].astype(str))
    laps["Team"] = laps["team_name"].map(team_key)

    # --- pit stops: in-lap is the lap the pit entry happens on. OpenF1 has no pit
    # records for some early-2023 races, so also infer in-laps from out-lap flags
    # and from stint changes.
    pits = pd.DataFrame(data["pit"])
    in_laps = set()
    if not pits.empty:
        in_laps |= set(zip(pits["driver_number"], pits["lap_number"].astype(int)))
    out_flag = laps.loc[laps["is_pit_out_lap"].astype("boolean").fillna(False).to_numpy(bool)
                        & (laps["lap_number"] > 1)]
    in_laps |= set(zip(out_flag["driver_number"], out_flag["lap_number"] - 1))
    if not tyre.empty:
        nxt = tyre.sort_values(["driver_number", "lap_number"])
        change = nxt["Stint"].ne(nxt.groupby("driver_number")["Stint"].shift(-1)) & \
            nxt.groupby("driver_number")["Stint"].shift(-1).notna()
        in_laps |= set(zip(nxt.loc[change, "driver_number"], nxt.loc[change, "lap_number"]))
    laps["IsPitInLap"] = [(d, l) in in_laps for d, l in zip(laps["driver_number"], laps["lap_number"])]
    # Out-lap: OpenF1 flag, or the lap after a recorded pit entry.
    after_pit = np.array([(d, l - 1) in in_laps for d, l in zip(laps["driver_number"], laps["lap_number"])],
                         dtype=bool)
    laps["IsPitOutLap"] = laps["is_pit_out_lap"].astype("boolean").fillna(False).to_numpy(bool) | after_pit

    # --- weather (track temp, rainfall) by nearest previous sample
    weather = pd.DataFrame(data["weather"])
    laps = laps.sort_values("date_start")
    if not weather.empty:
        weather["date"] = _to_ts(weather["date"])
        weather = weather.sort_values("date")[["date", "track_temperature", "air_temperature", "rainfall"]]
        laps = pd.merge_asof(laps, weather, left_on="date_start", right_on="date", direction="backward")
        laps = laps.drop(columns="date")
    else:
        laps["track_temperature"] = np.nan
        laps["air_temperature"] = np.nan
        laps["rainfall"] = 0

    # --- gap to the car ahead and running position (dirty air / track position)
    gaps = session_gaps(key, laps, fetch=fetch_gaps)
    laps = laps.merge(gaps, on=["driver_number", "lap_number"], how="left")
    for c in ("IntervalAhead", "GapToLeader", "Position"):
        laps[c] = pd.to_numeric(laps[c], errors="coerce")

    # --- neutralised (SC / VSC / red flag) by time overlap
    intervals = neutralised_intervals(pd.DataFrame(data["race_control"]))
    lap_end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(120), unit="s")
    neutral = np.zeros(len(laps), dtype=bool)
    for t0, t1 in intervals:
        neutral |= ((laps["date_start"] < t1) & (lap_end > t0)).to_numpy()
    laps["IsNeutralised"] = neutral

    # --- session-level descriptors
    season = int(session["year"])
    laps["SessionKey"] = key
    laps["Season"] = season
    laps["Circuit"] = session["circuit_short_name"]
    laps["Country"] = session.get("country_name")
    laps["RaceDate"] = pd.Timestamp(session["date_start"]).tz_convert("UTC")
    laps["TotalLaps"] = total_laps
    laps["RaceProgress"] = laps["lap_number"] / total_laps

    # --- fuel correction: linear burn from start_fuel to 0 across the race distance
    fuel0 = start_fuel_kg(season) * (SPRINT_FUEL_FRACTION if session.get("session_name") == "Sprint" else 1.0)
    laps["SessionType"] = session.get("session_name", "Race")
    laps["FuelKg"] = fuel0 * (1 - (laps["lap_number"] - 1) / total_laps)
    laps["LapTime"] = laps["lap_duration"]
    laps["LapTimeFC"] = laps["LapTime"] - laps["FuelKg"] * FUEL_EFFECT_S_PER_KG

    laps = laps.rename(columns={"lap_number": "LapNumber", "driver_number": "DriverNumber",
                                "track_temperature": "TrackTemp", "air_temperature": "AirTemp",
                                "rainfall": "Rainfall"})
    laps = _flag_clean(laps)

    keep = ["SessionKey", "Season", "Circuit", "Country", "RaceDate", "TotalLaps",
            "DriverNumber", "Driver", "Team", "LapNumber", "RaceProgress", "date_start",
            "LapTime", "LapTimeFC", "FuelKg", "Compound", "Stint", "TyreLife", "TyreAgeAtStart",
            "TrackTemp", "AirTemp", "Rainfall", "IsPitInLap", "IsPitOutLap", "IsNeutralised",
            "IntervalAhead", "GapToLeader", "Position", "SessionType", "IsClean", "ExcludeReason"]
    return laps[keep].sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)


def _flag_clean(laps: pd.DataFrame) -> pd.DataFrame:
    """Mark laps usable for training. First failing rule wins as the reason."""
    reason = pd.Series("", index=laps.index, dtype=object)

    def mark(mask, why):
        nonlocal reason
        reason = reason.mask((reason == "") & mask, why)

    mark(laps["LapTime"].isna(), "no_time")
    mark(laps["LapNumber"] <= 1, "lap1")
    mark(laps["Compound"].isna() | (laps["Compound"] == "UNKNOWN"), "no_compound")
    mark(~laps["Compound"].isin(DRY_COMPOUNDS), "not_dry_compound")
    # Any car on inters/wets that lap → the track is not representative of dry running.
    wet_laps = set(laps.loc[laps["Compound"].isin(["INTERMEDIATE", "WET"]), "LapNumber"])
    mark(laps["LapNumber"].isin(wet_laps), "wet_track")
    mark(laps["Rainfall"].fillna(0) > 0, "rain")
    mark(laps["IsPitInLap"], "pit_in")
    mark(laps["IsPitOutLap"], "pit_out")
    mark(laps["IsNeutralised"], "sc_vsc_red")

    # Field-wide slow laps catch neutralisations race control parsing missed.
    valid = reason == ""
    race_med = laps.loc[valid, "LapTime"].median()
    field_med = laps.loc[valid].groupby("LapNumber")["LapTime"].median()
    slow_field = laps["LapNumber"].map(field_med) > NEUTRALISED_FIELD_FACTOR * race_med
    mark(slow_field.fillna(False), "slow_field_lap")

    # Per-driver slow laps (traffic, mistakes, damage).
    valid = reason == ""
    drv_med = laps.loc[valid].groupby("DriverNumber")["LapTime"].median()
    mark(laps["LapTime"] > SLOW_LAP_FACTOR * laps["DriverNumber"].map(drv_med), "slow_driver_lap")

    laps["ExcludeReason"] = reason
    laps["IsClean"] = reason == ""
    return laps


# --------------------------------------------------------------------------- pit loss

def pit_stop_losses(laps: pd.DataFrame) -> pd.DataFrame:
    """Time lost per green-flag pit stop: (in-lap + out-lap) − 2 × local clean pace.

    Local pace is the driver's median clean lap within ±6 laps. This is what a
    strategy simulation needs: the extra time a stop costs versus staying out,
    including the in/out lap tyre and pit-lane effects.
    """
    out = []
    for (sk, drv), g in laps.groupby(["SessionKey", "DriverNumber"]):
        g = g.set_index("LapNumber")
        clean = g[g["IsClean"]]["LapTime"]
        for lap in g.index[g["IsPitInLap"]]:
            if lap + 1 not in g.index:
                continue
            in_lap, out_lap = g.loc[lap], g.loc[lap + 1]
            if in_lap["IsNeutralised"] or out_lap["IsNeutralised"]:
                continue
            if pd.isna(in_lap["LapTime"]) or pd.isna(out_lap["LapTime"]):
                continue
            near = clean[(clean.index >= lap - 6) & (clean.index <= lap + 7)]
            if len(near) < 3:
                continue
            loss = in_lap["LapTime"] + out_lap["LapTime"] - 2 * near.median()
            out.append({"SessionKey": sk, "Season": g["Season"].iloc[0], "Circuit": g["Circuit"].iloc[0],
                        "DriverNumber": drv, "Driver": g["Driver"].iloc[0], "LapNumber": lap,
                        "PitLoss": loss})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # Drop botched stops / penalties / damage stops.
    return df[(df["PitLoss"] > 10) & (df["PitLoss"] < 45)]


# --------------------------------------------------------------------------- multi-season

def build_dataset(seasons, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(laps, pit_losses) for all finished races of the seasons (uses the cache)."""
    frames = []
    for s in finished_races(seasons):
        df = build_session_laps(s)
        if df.empty:
            if verbose:
                print(f"  skip {s['year']} {s['circuit_short_name']}: no lap data")
            continue
        frames.append(df)
        if verbose:
            print(f"  {s['year']} {s['circuit_short_name']:<20} laps={len(df):5d} clean={df['IsClean'].sum():5d}")
    laps = pd.concat(frames, ignore_index=True)
    return laps, pit_stop_losses(laps)


# --------------------------------------------------------------------------- extra training data

def build_extra(seasons, verbose: bool = True) -> pd.DataFrame:
    """Extra laps for training the tyre model, keyed to their race weekend (``Weekend`` =
    the race's session key, so evaluations can exclude test weekends):

    * sprint races: full lap tables, cleaned like races;
    * practice long runs: each run gets its own intercept (``DriverNumber`` = driver × 100
      + stint), because fuel loads are unknown. They therefore inform degradation (how
      lap time changes along a run), not the pace gap between compounds.
    """
    from .fetch import finished_races, finished_sessions
    from .weekend import long_runs, practice_sessions
    races = finished_races(seasons)
    race_by_meeting = {r["meeting_key"]: r for r in races}
    frames = []
    for s in finished_sessions(seasons, "Sprint"):
        race = race_by_meeting.get(s["meeting_key"])
        if race is None:
            continue
        df = build_session_laps(s)
        if df.empty:
            continue
        frames.append(df.assign(Weekend=race["session_key"]))
        if verbose:
            print(f"  sprint   {s['year']} {s['circuit_short_name']:<20} clean={df['IsClean'].sum():5d}")
    for race in races:
        total = None
        for ps in practice_sessions(race):
            if total is None:
                total = _race_laps(race)
            runs = long_runs(ps, total)
            if runs.empty:
                continue
            runs = runs.assign(
                Weekend=race["session_key"], SessionType="Practice",
                DriverNumber=runs["DriverNumber"].astype(int) * 100 + runs["Stint"].astype(int),
                RaceDate=pd.Timestamp(race["date_start"]).tz_convert("UTC"))
            frames.append(runs)
            if verbose:
                print(f"  practice {race['year']} {race['circuit_short_name']:<20} {ps['session_name']}: "
                      f"{len(runs)} long-run laps")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _race_laps(race: dict) -> int:
    laps = openf1.cached_get("laps", {"session_key": race["session_key"]}, str(race["session_key"]))
    return max((l["lap_number"] for l in laps), default=57)
