"""Live races, step 1: learning this race's tyre behaviour from its own laps.

During a race, every completed lap says something about how the tyres behave today. The
question for live re-planning is whether that makes the rest-of-race predictions better
than the pre-race model (history, optionally calibrated on practice). Here we replay past
races: at lap k we fit a per-compound offset + wear correction on laps 1..k only
(``in_race_correction``; the same ridge form as the practice calibration, with each
driver's own intercept) and score the predictions for laps k+1..N.

    python -m f1strat.live              # evaluation on the 2025-26 races (~10 min)

Result (2026-11-28, 43 races): weak shrinkage hurts (penalty 3-10 over-fits the opening
laps, which are driven differently). Practice calibration + in-race correction with
penalty 300 (``LIVE_PENALTY``) is best: from 35% race distance on, rest-of-race lap error
-0.003 / -0.010 / -0.015 s at 35 / 50 / 65% and wear-rate error -0.003…-0.005 s/lap
(intervals exclude zero from 50%). A real but small gain (2-3%); the wear-rate part comes
mostly from practice. Live value will have to come mainly from race state (neutralisations,
rivals' stops, track position), not from re-learning the tyres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import clean_dry
from .weekend import CalibratedModel, fit_correction

FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8)
PENALTIES = (3.0, 10.0, 30.0, 100.0)
LIVE_PENALTY = 300.0   # in-race correction strength used live (see module docstring)
MIN_STINT_LAPS = 8


def in_race_correction(model, race: pd.DataFrame, k: int, penalty: float = LIVE_PENALTY):
    """``model`` corrected with this race's clean laps up to and including lap ``k``."""
    past = race[race["LapNumber"] <= k]
    corr = fit_correction(model, past, penalty={"r_off": penalty, "r_deg": penalty})
    return CalibratedModel(model, corr)


def future_scores(model, race: pd.DataFrame, k: int) -> dict:
    """Prediction quality on laps after ``k``: lap-shape error (residual after each
    driver's own median over those laps) and the wear-rate error of stints that start
    after ``k`` (slope of lap time vs tyre life, s/lap)."""
    fut = clean_dry(race[race["LapNumber"] > k])
    if len(fut) < 50:
        return {}
    fut = fut.assign(f=model.predict_delta(fut))
    r = fut["LapTimeFC"] - fut["f"]
    r = r - r.groupby(fut["DriverNumber"]).transform("median")
    errs = []
    for (_, _), g in fut.groupby(["DriverNumber", "Stint"]):
        start = race[(race["DriverNumber"] == g["DriverNumber"].iloc[0]) & (race["Stint"] == g["Stint"].iloc[0])]["LapNumber"].min()
        if start <= k or len(g) < MIN_STINT_LAPS or g["TyreLife"].nunique() < MIN_STINT_LAPS:
            continue
        x = g["TyreLife"].to_numpy(float)
        errs.append(np.polyfit(x, g["f"].to_numpy(float), 1)[0] - np.polyfit(x, g["LapTimeFC"].to_numpy(float), 1)[0])
    return {"lap_mae": float(r.abs().mean()), "laps": int(len(fut)),
            "slope_mae": float(np.mean(np.abs(errs))) if errs else np.nan, "stints": len(errs)}


def evaluate_learning(start: str = "2025-01-01", fractions=FRACTIONS, penalties=PENALTIES,
                      verbose: bool = True) -> pd.DataFrame:
    """Rolling: before each race since ``start`` train on earlier races; at each lap
    fraction compare pre-race / practice-calibrated / in-race-corrected predictions of the
    rest of the race."""
    import time
    from . import config
    from .model import LapModel, load_compounds
    from .weekend import fit_practice_wear
    laps = pd.read_parquet(config.LAPS_PATH)
    extra = pd.read_parquet(config.EXTRA_LAPS_PATH) if config.EXTRA_LAPS_PATH.exists() else pd.DataFrame()
    prac = extra[extra["SessionName"].fillna("").str.startswith("Practice")] if len(extra) else extra
    comp = load_compounds()
    dates = pd.to_datetime(laps["RaceDate"], utc=True)
    order = dates.groupby(laps["SessionKey"]).first().sort_values()
    rows, t0 = [], time.time()
    for sk, d in order.items():
        if d < pd.Timestamp(start, tz="UTC"):
            continue
        race = laps[laps["SessionKey"] == sk]
        if len(clean_dry(race)) < 200:
            continue
        model = LapModel(kind="hier").fit(laps[dates < d], compounds=comp)
        fp = prac[prac["Weekend"] == sk] if len(prac) else prac
        fp_model = CalibratedModel(model, fit_practice_wear(model, fp)) if len(fp) else None
        n = int(race["TotalLaps"].iloc[0])
        for f in fractions:
            k = int(round(f * n))
            base = {"SessionKey": sk, "Circuit": race["Circuit"].iloc[0], "Season": int(race["Season"].iloc[0]),
                    "frac": f, "k": k}
            variants = {"pre-race": model}
            if fp_model is not None:
                variants["practice"] = fp_model
            for p in penalties:
                variants[f"in-race p{p:g}"] = in_race_correction(model, race, k, p)
                if fp_model is not None:
                    variants[f"practice + in-race p{p:g}"] = in_race_correction(fp_model, race, k, p)
            for name, m in variants.items():
                sc = future_scores(m, race, k)
                if sc:
                    rows.append({**base, "variant": name, **sc})
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] {race['Circuit'].iloc[0]} {int(race['Season'].iloc[0])}", flush=True)
    return pd.DataFrame(rows)


def summarise_learning(r: pd.DataFrame, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per lap fraction and variant: mean errors and the paired change vs pre-race (90%
    interval from resampling races)."""
    rng = np.random.default_rng(seed)
    out = []
    for (f, v), g in r.groupby(["frac", "variant"]):
        row = {"frac": f, "variant": v, "races": g["SessionKey"].nunique(), "lap_mae": g["lap_mae"].mean(),
               "slope_mae": g["slope_mae"].mean()}
        base = r[(r["frac"] == f) & (r["variant"] == "pre-race")].set_index("SessionKey")
        gg = g.set_index("SessionKey")
        for col in ("lap_mae", "slope_mae"):
            d = (gg[col] - base[col].reindex(gg.index)).dropna().to_numpy()
            if len(d) and v != "pre-race":
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
                row[f"d_{col}"], row[f"d_{col}_lo"], row[f"d_{col}_hi"] = d.mean(), *np.percentile(bs, [5, 95])
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    from . import config
    res = evaluate_learning()
    res.to_parquet(config.EVAL_DIR / "live_learning.parquet", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
        print(summarise_learning(res).round(4).to_string(index=False))
