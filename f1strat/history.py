"""Older races (2018–2022) from F1's public timing archive, via FastF1, for wet-race work.

OpenF1 starts in 2023, which leaves only ~8 races with real intermediate running: too few
to learn when slicks and intermediates cross over. FastF1 reads F1's live-timing archive
back to 2018 (no account needed; credentials are never used). We keep:

* ``wet_laps.parquet``: every lap of races with wet running (≥ WET_MIN_LAPS laps on
  intermediates/wets), 2018–2022 from FastF1 plus 2023+ from our OpenF1 lap table, in one
  schema (see ``COLUMNS``);
* ``dry_refs.parquet``: per circuit and season, a dry-pace reference (25th percentile of
  clean green laps on slicks) from every race loaded, wet or dry.

    python -m f1strat.history            # 1-2 h the first time (FastF1 allows 500 calls/h; cached after)
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from . import config

SEASONS = (2018, 2019, 2020, 2021, 2022)
WET = ("INTERMEDIATE", "WET")
SLICKS = ("SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT", "SUPERHARD")
WET_MIN_LAPS = 50
WET_LAPS_PATH = config.ARTIFACTS_DIR / "wet_laps.parquet"
DRY_REFS_PATH = config.ARTIFACTS_DIR / "dry_refs.parquet"

COLUMNS = ["SessionKey", "Source", "Season", "Circuit", "TotalLaps", "DriverNumber", "Driver", "Team", "LapNumber",
           "LapTime", "Compound", "TyreLife", "Stint", "IsPitInLap", "IsPitOutLap", "IsNeutralised", "Rainfall",
           "TrackTemp", "t", "Position"]
# FastF1 location -> the circuit names used elsewhere (OpenF1 circuit_short_name)
CIRCUIT_NAMES = {"São Paulo": "Interlagos", "Sao Paulo": "Interlagos", "Monaco": "Monte Carlo",
                 "Yas Island": "Yas Marina Circuit", "Yas Marina": "Yas Marina Circuit", "Montréal": "Montreal",
                 "Spielberg": "Spielberg", "Le Castellet": "Paul Ricard", "Mexico City": "Mexico City",
                 "Miami": "Miami", "Melbourne": "Melbourne", "Baku": "Baku", "Barcelona": "Catalunya",
                 "Budapest": "Hungaroring", "Imola": "Imola", "Jeddah": "Jeddah", "Sakhir": "Sakhir",
                 "Singapore": "Singapore", "Suzuka": "Suzuka", "Zandvoort": "Zandvoort", "Monza": "Monza",
                 "Austin": "Austin", "Silverstone": "Silverstone", "Spa-Francorchamps": "Spa-Francorchamps",
                 "Shanghai": "Shanghai", "Sochi": "Sochi", "Istanbul": "Istanbul", "Portimão": "Portimao",
                 "Mugello": "Mugello", "Nürburgring": "Nurburgring", "Hockenheim": "Hockenheim",
                 "Lusail": "Lusail", "Losail": "Lusail"}


def dry_reference(laps: pd.DataFrame) -> tuple[float, int]:
    """25th percentile of green, non-pit laps on slicks with no rain (and no wet tyres on track)."""
    wet_lap = set(laps.loc[laps["Compound"].isin(WET), "LapNumber"])
    ok = laps[laps["Compound"].isin(SLICKS) & ~laps["IsPitInLap"] & ~laps["IsPitOutLap"] & ~laps["IsNeutralised"]
              & (laps["Rainfall"].fillna(0) == 0) & ~laps["LapNumber"].isin(wet_lap) & (laps["LapNumber"] > 1)
              & laps["LapTime"].notna()]
    return (float(ok["LapTime"].quantile(0.25)), int(len(ok))) if len(ok) else (np.nan, 0)


def _from_fastf1(session, season: int, rnd: int) -> pd.DataFrame:
    l = session.laps
    if l is None or l.empty:
        return pd.DataFrame(columns=COLUMNS)
    loc = str(session.event["Location"])
    t = l["LapStartTime"].dt.total_seconds()
    out = pd.DataFrame({
        "SessionKey": f"ff1-{season}-{rnd:02d}", "Source": "fastf1", "Season": season,
        "Circuit": CIRCUIT_NAMES.get(loc, loc), "TotalLaps": int(session.total_laps or l["LapNumber"].max()),
        "DriverNumber": pd.to_numeric(l["DriverNumber"], errors="coerce"), "Driver": l["Driver"], "Team": l["Team"],
        "LapNumber": l["LapNumber"].astype(float), "LapTime": l["LapTime"].dt.total_seconds(),
        "Compound": l["Compound"].fillna("UNKNOWN").astype(str).str.upper(), "TyreLife": l["TyreLife"],
        "Stint": l["Stint"], "IsPitInLap": l["PitInTime"].notna(), "IsPitOutLap": l["PitOutTime"].notna(),
        "IsNeutralised": l["TrackStatus"].fillna("").astype(str).str.contains("[4567]"),
        "t": t, "Position": l["Position"],
    })
    w = session.weather_data
    if w is not None and not w.empty and out["t"].notna().any():
        ww = pd.DataFrame({"tw": w["Time"].dt.total_seconds(), "Rainfall": w["Rainfall"].astype(float),
                           "TrackTemp": w["TrackTemp"].astype(float)}).sort_values("tw")
        o = out.reset_index().sort_values("t")
        o = pd.merge_asof(o, ww, left_on="t", right_on="tw", direction="backward").drop(columns="tw")
        out = o.sort_values("index").set_index("index")
    else:
        out["Rainfall"], out["TrackTemp"] = np.nan, np.nan
    return out[COLUMNS].reset_index(drop=True)


def _from_openf1(laps: pd.DataFrame) -> pd.DataFrame:
    l = laps.copy()
    l["Source"] = "openf1"
    l["t"] = pd.to_datetime(l["date_start"], utc=True).astype("int64") / 1e9
    return l[COLUMNS]


# A public archive file, used to check the archive is open. F1 answers 401 for the whole
# archive during race weekends (seen on the 2026 Qatar weekend, also outside sessions), as
# OpenF1 does during sessions. No credentials are ever sent.
PROBE_URL = "https://livetiming.formula1.com/static/2021/2021-09-26_Russian_Grand_Prix/2021-09-26_Race/WeatherData.jsonStream"
LOCK_WAIT_S = 900
WAIT_HOURS = 0.0          # how long to wait for a locked archive (set by --wait-hours)


class ArchiveLocked(RuntimeError):
    pass


def _wait_for_archive(verbose: bool, max_wait_h: float | None = None) -> None:
    max_wait_h = WAIT_HOURS if max_wait_h is None else max_wait_h
    import requests
    waited = 0.0
    while True:
        try:
            code = requests.get(PROBE_URL, timeout=30).status_code
        except requests.RequestException:
            code = -1
        if code == 200:
            return
        if waited >= max_wait_h * 3600:
            raise ArchiveLocked(f"F1 timing archive unavailable (HTTP {code}); it is locked during race weekends, "
                                "try again after the weekend (or pass --wait-hours)")
        if verbose:
            print(f"  archive answers HTTP {code} (live session?); waiting {LOCK_WAIT_S // 60} min", flush=True)
        time.sleep(LOCK_WAIT_S)
        waited += LOCK_WAIT_S


def _load(fastf1, season: int, rnd: int, laps: bool, verbose: bool, tries: int = 6):
    """Load one race session. Waits while the archive is locked (live session) and, on
    FastF1's client-side rate limit (500 calls/h), waits and retries."""
    from fastf1.exceptions import RateLimitExceededError
    for k in range(tries):
        _wait_for_archive(verbose)
        try:
            s = fastf1.get_session(season, rnd, "R")
            s.load(laps=laps, telemetry=False, weather=True, messages=False)
            return s
        except RateLimitExceededError:
            if verbose:
                print(f"  rate limit at {season} R{rnd}; waiting 10 min", flush=True)
            time.sleep(600)
    raise RuntimeError(f"{season} R{rnd}: still rate limited")


def fetch(seasons=SEASONS, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two passes: weather only for every race (cheap) to find races with rain, then full
    laps for those. Dry references come from each loaded race's own dry laps."""
    import fastf1
    logging.getLogger("fastf1").setLevel(logging.CRITICAL)
    cache = config.CACHE_DIR / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))  # noqa  (configure() in newer FastF1)
    wet, refs, cand, t0 = [], [], [], time.time()
    _wait_for_archive(verbose)                 # fail fast (or wait) before touching anything
    for season in seasons:
        sched = None
        for _ in range(6):
            try:
                sched = fastf1.get_event_schedule(season, include_testing=False)
                break
            except Exception:  # noqa: BLE001 - rate limit on the schedule request
                time.sleep(600)
        if sched is None:
            continue
        for _, ev in sched.iterrows():
            rnd = int(ev["RoundNumber"])
            try:
                s = _load(fastf1, season, rnd, laps=False, verbose=verbose)
                w = s.weather_data
                rain = float(w["Rainfall"].astype(float).mean()) if w is not None and len(w) else 0.0
            except ArchiveLocked:
                raise
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"  no weather {season} R{rnd}: {e}", flush=True)
                continue
            if rain > 0:
                cand.append((season, rnd))
            if verbose:
                print(f"[{time.time() - t0:5.0f}s] scan {season} R{rnd:02d} {ev['Location']:<20} rain {rain:.0%}", flush=True)
    for season, rnd in cand:
        try:
            s = _load(fastf1, season, rnd, laps=True, verbose=verbose)
            df = _from_fastf1(s, season, rnd)
        except ArchiveLocked:
            raise
        except Exception as e:  # noqa: BLE001 - missing/partial archive data: skip the race
            if verbose:
                print(f"  skip {season} R{rnd}: {e}", flush=True)
            continue
        if df.empty:
            continue
        ref, n = dry_reference(df)
        refs.append({"Season": season, "Circuit": df["Circuit"].iloc[0], "ref": ref, "n": n, "SessionKey": df["SessionKey"].iloc[0]})
        n_wet = int(df["Compound"].isin(WET).sum())
        if n_wet >= WET_MIN_LAPS:
            wet.append(df)
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] laps {season} R{rnd:02d} {df['Circuit'].iloc[0]:<20} wet laps {n_wet}", flush=True)
    return (pd.concat(wet, ignore_index=True) if wet else pd.DataFrame(columns=COLUMNS)), pd.DataFrame(refs)


def build(seasons=SEASONS, verbose: bool = True) -> pd.DataFrame:
    """Fetch the older seasons, add the OpenF1 wet races, save both tables."""
    old, refs = fetch(seasons, verbose)
    laps = pd.read_parquet(config.LAPS_PATH)
    wet_keys = laps.groupby("SessionKey")["Compound"].apply(lambda c: c.isin(WET).sum() >= WET_MIN_LAPS)
    new = _from_openf1(laps[laps["SessionKey"].isin(wet_keys[wet_keys].index)])
    for sk, r in laps.groupby("SessionKey"):
        ref, n = dry_reference(r)
        refs = pd.concat([refs, pd.DataFrame([{"Season": int(r["Season"].iloc[0]), "Circuit": r["Circuit"].iloc[0],
                                                "ref": ref, "n": n, "SessionKey": str(sk)}])], ignore_index=True)
    new["SessionKey"] = new["SessionKey"].astype(str)
    out = pd.concat([old, new], ignore_index=True)
    out.to_parquet(WET_LAPS_PATH, index=False)
    refs.to_parquet(DRY_REFS_PATH, index=False)
    if verbose:
        print(f"saved {WET_LAPS_PATH} ({out['SessionKey'].nunique()} wet races) and {DRY_REFS_PATH}")
    return out


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-hours", type=float, default=0.0, help="wait this long if the archive is locked")
    WAIT_HOURS = ap.parse_args().wait_hours
    try:
        build()
    except ArchiveLocked as e:
        sys.exit(str(e))
