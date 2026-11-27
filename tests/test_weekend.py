import numpy as np
import pandas as pd

from f1strat.weekend import fit_practice_wear


class Flat:
    """Stand-in model: predicts no tyre effect at all."""

    def predict_delta(self, df):
        return np.zeros(len(df))


def _runs(rng, compound, slope_per_lap, n_runs=12, laps=8):
    rows = []
    for r in range(n_runs):
        fuel_offset = rng.uniform(-2.0, 2.0)          # unknown practice fuel load: run level
        for life in range(1, laps + 1):
            rows.append({"SessionKey": 1, "DriverNumber": r, "Stint": compound, "Compound": compound,
                         "TyreLife": life, "LapTimeFC": 90 + fuel_offset + slope_per_lap * life + rng.normal(0, 0.05)})
    return rows


def test_recovers_wear_rate_and_ignores_run_levels():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(_runs(rng, "SOFT", 0.08) + _runs(rng, "HARD", 0.01))
    c = fit_practice_wear(Flat(), df, penalty=1e-6)
    # slope is in s per 10 laps of tyre life
    assert abs(c.slope["SOFT"] / 10 - 0.08) < 0.01
    assert abs(c.slope["HARD"] / 10 - 0.01) < 0.01
    assert c.off == {"SOFT": 0.0, "HARD": 0.0}     # offsets never come from practice
    # the penalty shrinks towards history (no correction), never past it
    shrunk = fit_practice_wear(Flat(), df, penalty=30.0)
    assert 0 < shrunk.slope["SOFT"] < c.slope["SOFT"]


def test_empty_practice_is_no_correction():
    c = fit_practice_wear(Flat(), pd.DataFrame(columns=["Compound", "LapTimeFC", "TyreLife"]))
    assert c.slope == {} and c.off == {}
