"""Small OpenF1 client with on-disk caching, rate limiting and retries.

Every response for a finished session is cached as JSON under cache/openf1/, so a
full rebuild after the first download is offline and fast.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import OPENF1_CACHE

# Offline mode (the static website build): only the bundled cache is used, never the network.
OFFLINE = os.environ.get("F1STRAT_OFFLINE") == "1"

try:
    import requests
except ImportError:          # e.g. in the browser build, which runs offline anyway
    requests = None

BASE_URL = "https://api.openf1.org/v1"

# OpenF1's free tier allows a few requests per second and a per-minute cap;
# stay comfortably under both.
_MIN_INTERVAL_S = 0.6
_last_call = 0.0
_session = None


class OpenF1Error(RuntimeError):
    pass


def _throttle() -> None:
    global _last_call
    wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _get(endpoint: str, params: dict, retries: int = 6) -> list[dict]:
    global _session
    url = f"{BASE_URL}/{endpoint}"
    if OFFLINE or requests is None:
        raise OpenF1Error(f"offline: {endpoint} {params} is not in the bundled data")
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = "f1-strategy-model/0.2 (+python-requests)"
    backoff = 5.0
    for attempt in range(retries):
        _throttle()
        try:
            resp = _session.get(url, params=params, timeout=60)
        except requests.RequestException as exc:
            err = str(exc)
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                # OpenF1 answers 404 for "no results".
                return []
            err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise OpenF1Error(f"{url} {params} -> {err}")
        time.sleep(backoff)
        backoff = min(backoff * 2, 120)
    raise OpenF1Error(f"{url} {params} failed after {retries} attempts: {err}")


def _cache_path(endpoint: str, key: str) -> Path:
    return OPENF1_CACHE / endpoint / f"{key}.json"


def cached_get(endpoint: str, params: dict, cache_key: str | None, use_cache: bool = True) -> list[dict]:
    """GET with an optional disk cache. Pass cache_key=None to never cache."""
    if cache_key is not None and (use_cache or OFFLINE):
        path = _cache_path(endpoint, cache_key)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    data = _get(endpoint, params)
    if cache_key is not None:
        path = _cache_path(endpoint, cache_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return data


def sessions(year: int, session_name: str = "Race") -> list[dict]:
    """Sessions of a season. Seasons still in progress are re-fetched each call."""
    key = f"{year}_{session_name.replace(' ', '_')}"
    finished_season = year < datetime.now(timezone.utc).year
    return cached_get("sessions", {"year": year, "session_name": session_name},
                      key, use_cache=finished_season)


def session_is_finished(session: dict, margin_hours: float = 6.0) -> bool:
    if session.get("is_cancelled"):
        return False
    end = datetime.fromisoformat(session["date_end"])
    return (datetime.now(timezone.utc) - end).total_seconds() > margin_hours * 3600


SESSION_ENDPOINTS = ("laps", "stints", "pit", "race_control", "weather", "drivers")


def session_data(session_key: int, endpoints=SESSION_ENDPOINTS) -> dict[str, list[dict]]:
    """All per-session payloads needed to build the lap table."""
    return {ep: cached_get(ep, {"session_key": session_key}, str(session_key)) for ep in endpoints}
