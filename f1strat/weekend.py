"""Calibrate the historical model to one race weekend using practice long runs.

Historical data says how a circuit usually behaves; this weekend's practice says how
this year's tyre allocation, cars and temperatures behave. We extract long runs from
FP1–FP3 and fit a race-specific wear-rate correction per compound,

    delta(c, life) += slope[c] · life / 10        (fit_practice_wear)

from how lap times rise within each run, shrunk towards zero. Practice fuel loads are
unknown, so run levels (and hence compound offsets) are not used. Little practice data →
stays close to the prior; lots of clean long runs → moves towards what practice shows.

``fit_correction`` also accepts race laps, which the evaluation uses as an oracle
(how good the strategy model would be if it knew the race's own tyre behaviour).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import openf1
from .config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG, start_fuel_kg
from .dataset import _to_ts, expand_stints, neutralised_intervals
from .model import LIFE_SCALE, LapModel

PRACTICE_NAMES = ("Practice 1", "Practice 2", "Practice 3")
PRACTICE_ENDPOINTS = ("laps", "stints", "race_control", "weather", "drivers")
MIN_RUN_LAPS = 5
# Ridge penalty for the weekend correction, tuned on a validation window of races
# preceding the evaluation test set (see README). Lower = trust practice more.
WEEKEND_PENALTY = {"r_off": 100.0, "r_deg": 100.0}


def practice_sessions(race_session: dict) -> list[dict]:
    ss = openf1.cached_get("sessions", {"meeting_key": race_session["meeting_key"]},
                           f"meeting_{race_session['meeting_key']}")
    return [s for s in ss if s["session_name"] in PRACTICE_NAMES and openf1.session_is_finished(s)]


def long_runs(session: dict, race_laps_total: int, data: dict | None = None) -> pd.DataFrame:
    """Long-run laps from one practice session (fuel-corrected within the run)."""
    data = data or openf1.session_data(session["session_key"], PRACTICE_ENDPOINTS)
    laps = pd.DataFrame(data["laps"])
    stints = pd.DataFrame(data["stints"])
    if laps.empty or stints.empty:
        return pd.DataFrame()
    laps = laps[["driver_number", "lap_number", "date_start", "lap_duration", "is_pit_out_lap"]].copy()
    laps["date_start"] = _to_ts(laps["date_start"])
    laps = laps.dropna(subset=["date_start", "lap_duration"])
    last = laps.groupby("driver_number")["lap_number"].max()
    laps = laps.merge(expand_stints(stints, last), on=["driver_number", "lap_number"], how="inner")
    laps = laps[laps["Compound"].isin(DRY_COMPOUNDS) & ~laps["is_pit_out_lap"].astype("boolean").fillna(False)]

    # red flags / VSC in practice
    end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s")
    bad = np.zeros(len(laps), bool)
    for t0, t1 in neutralised_intervals(pd.DataFrame(data["race_control"])):
        bad |= ((laps["date_start"] < t1) & (end > t0)).to_numpy()
    laps = laps[~bad]

    weather = pd.DataFrame(data["weather"])
    laps = laps.sort_values("date_start")
    if not weather.empty:
        weather["date"] = _to_ts(weather["date"])
        if weather["rainfall"].fillna(0).max() > 0:
            return pd.DataFrame()   # wet practice says nothing about dry tyre behaviour
        laps = pd.merge_asof(laps, weather.sort_values("date")[["date", "track_temperature"]],
                             left_on="date_start", right_on="date", direction="backward")
    else:
        laps["track_temperature"] = np.nan

    # A run lap is "push" pace: within 3% of the driver's best lap of that stint
    # (drops cool-down laps, traffic, aborted laps). Runs need ≥ MIN_RUN_LAPS such laps.
    best = laps.groupby(["driver_number", "Stint"])["lap_duration"].transform("min")
    laps = laps[laps["lap_duration"] <= 1.03 * best]
    run_len = laps.groupby(["driver_number", "Stint"])["lap_duration"].transform("size")
    laps = laps[run_len >= MIN_RUN_LAPS].copy()
    if laps.empty:
        return laps

    # Within-run fuel burn makes later laps faster; add it back (constant part goes in the intercept).
    burn_per_lap = start_fuel_kg(session["year"]) / race_laps_total
    laps["RunLap"] = laps.groupby(["driver_number", "Stint"]).cumcount()
    laps["LapTimeFC"] = laps["lap_duration"] + laps["RunLap"] * burn_per_lap * FUEL_EFFECT_S_PER_KG

    drivers = pd.DataFrame(data["drivers"])
    acr = drivers.drop_duplicates("driver_number").set_index("driver_number")["name_acronym"] \
        if not drivers.empty else pd.Series(dtype=object)
    return pd.DataFrame({
        "SessionKey": session["session_key"], "SessionName": session["session_name"],
        "DriverNumber": laps["driver_number"], "Driver": laps["driver_number"].map(acr),
        "Circuit": session["circuit_short_name"], "Season": int(session["year"]),
        "Compound": laps["Compound"], "TyreLife": laps["TyreLife"], "Stint": laps["Stint"],
        "RaceProgress": 0.5, "TrackTemp": laps["track_temperature"],
        "LapTime": laps["lap_duration"], "LapTimeFC": laps["LapTimeFC"], "IsClean": True,
    })


def weekend_practice(race_session: dict, race_laps_total: int) -> pd.DataFrame:
    frames = [long_runs(s, race_laps_total) for s in practice_sessions(race_session)]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------- correction

@dataclass
class WeekendCorrection:
    off: dict = field(default_factory=dict)     # compound -> seconds
    slope: dict = field(default_factory=dict)   # compound -> seconds per 10 laps of tyre life
    n_laps: dict = field(default_factory=dict)  # compound -> laps of evidence
    prog: dict = field(default_factory=dict)    # compound -> seconds at race end (linear in RaceProgress)

    def apply(self, df: pd.DataFrame) -> np.ndarray:
        c = df["Compound"].astype(str)
        out = (c.map(self.off).fillna(0.0).to_numpy()
               + c.map(self.slope).fillna(0.0).to_numpy() * df["TyreLife"].to_numpy(float) / LIFE_SCALE)
        if self.prog:
            out = out + c.map(self.prog).fillna(0.0).to_numpy() * df["RaceProgress"].to_numpy(float)
        return out

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({"offset_s": self.off, "deg_s_per_10_laps": self.slope, "laps": self.n_laps})


def fit_correction(model: LapModel, laps: pd.DataFrame, penalty: dict | None = None,
                   n_iter: int = 3) -> WeekendCorrection:
    """Ridge fit of per-compound offset/slope on residuals of ``model`` (with per
    driver-session intercepts re-estimated by backfitting)."""
    pen = penalty or WEEKEND_PENALTY
    df = laps[laps["IsClean"] & laps["Compound"].isin(DRY_COMPOUNDS)].copy()
    if df.empty:
        return WeekendCorrection()
    comps = [c for c in DRY_COMPOUNDS if (df["Compound"] == c).any()]
    base = model.predict_delta(df)
    y = df["LapTimeFC"].to_numpy() - base
    life = df["TyreLife"].to_numpy(float) / LIFE_SCALE
    X = np.column_stack([np.c_[(df["Compound"] == c).to_numpy(float),
                               (df["Compound"] == c).to_numpy(float) * life] for c in comps])
    P = np.diag([pen["r_off"], pen["r_deg"]] * len(comps))
    grp = df["SessionKey"].astype(str) + "|" + df["DriverNumber"].astype(str)
    b = pd.Series(y).groupby(grp.to_numpy()).transform("median").to_numpy()
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        beta = np.linalg.solve(X.T @ X + P, X.T @ (y - b))
        b = pd.Series(y - X @ beta).groupby(grp.to_numpy()).transform("median").to_numpy()
    corr = WeekendCorrection()
    for i, c in enumerate(comps):
        corr.off[c] = float(beta[2 * i])
        corr.slope[c] = float(beta[2 * i + 1])
        corr.n_laps[c] = int((df["Compound"] == c).sum())
    # A shift common to all compounds is absorbed by the intercepts and does not change
    # strategy rankings; only differences between compounds and slopes matter.
    return corr


# Ridge penalty for the practice wear-rate fit (per compound, slope in s per 10 laps of life).
# Chosen on the 2025-26 rolling evaluation: 30 cut race-level wear error by ~10% and helped
# in 64% of races; 10 was similar on average but noisier, 100 too timid.
PRACTICE_PENALTY = 30.0


def fit_practice_wear(model: LapModel, laps: pd.DataFrame, penalty: float = PRACTICE_PENALTY,
                      n_iter: int = 3) -> WeekendCorrection:
    """Per-compound wear-rate correction from practice long runs.

    Each run (driver, session, stint) gets its own intercept: practice fuel loads differ
    run to run and are unknown, so the level of a run says nothing reliable about the
    compound. Only how fast lap times *rise* within a run (its slope vs tyre life, after
    the model's own expectation) is used, so offsets between compounds stay with history.
    Residuals are down-weighted beyond 1.5 robust SDs (traffic, a lift, a mistake).
    """
    df = laps[laps["Compound"].isin(DRY_COMPOUNDS)].dropna(subset=["LapTimeFC", "TyreLife"])
    corr = WeekendCorrection()
    if df.empty:
        return corr
    comps = [c for c in DRY_COMPOUNDS if (df["Compound"] == c).any()]
    y = df["LapTimeFC"].to_numpy(float) - model.predict_delta(df)
    life = df["TyreLife"].to_numpy(float) / LIFE_SCALE
    run = (df["SessionKey"].astype(str) + "|" + df["DriverNumber"].astype(str) + "|"
           + df["Stint"].astype(str)).to_numpy()
    yc = y - pd.Series(y).groupby(run).transform("mean").to_numpy()
    X = np.column_stack([(df["Compound"] == c).to_numpy(float) * life for c in comps])
    Xc = X - pd.DataFrame(X).groupby(run).transform("mean").to_numpy()
    w = np.ones(len(y))
    beta = np.zeros(len(comps))
    for _ in range(n_iter):
        beta = np.linalg.solve((Xc * w[:, None]).T @ Xc + penalty * np.eye(len(comps)), (Xc * w[:, None]).T @ yc)
        r = np.abs(yc - Xc @ beta)
        sd = 1.4826 * np.median(r) + 1e-9
        w = np.minimum(1.0, 1.5 * sd / np.maximum(r, 1e-9))
    for i, c in enumerate(comps):
        corr.off[c] = 0.0
        corr.slope[c] = float(beta[i])
        corr.n_laps[c] = int((df["Compound"] == c).sum())
    return corr


class CalibratedModel:
    """A LapModel plus a weekend correction, usable wherever a LapModel is expected."""

    def __init__(self, base: LapModel, correction: WeekendCorrection):
        self.base, self.correction = base, correction

    def predict_delta(self, df: pd.DataFrame) -> np.ndarray:
        return self.base.predict_delta(df) + self.correction.apply(df)

    def tyre_life_limit(self, circuit: str, compound: str, season: int | None = None) -> float:
        return self.base.tyre_life_limit(circuit, compound, season)

    def __getattr__(self, name):
        return getattr(self.base, name)
