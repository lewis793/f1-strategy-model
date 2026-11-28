import numpy as np
import pandas as pd
import pytest

from f1strat import core
from f1strat.strategy import Optimiser, RaceSetup
from f1strat.tyres import Inventory
from f1strat.uncertainty import combined_p_best
from f1strat.weekend import CalibratedModel, WeekendCorrection
from tests.test_strategy import FakeModel

N = 40
CORR = {"off": {"SOFT": 0.3}, "slope": {"HARD": 0.2}, "prog": {"MEDIUM": -0.8, "SOFT": 0.5}}

needs_engine = pytest.mark.skipif(not core.available(), reason="Rust engine not built")


def setup():
    return RaceSetup("X", 2024, N, 20.0, inventory=Inventory.typical(True))


@needs_engine
def test_progress_correction_same_in_python_and_engine():
    # Python applies the correction while predicting the grid; the engine applies it to
    # the uncorrected grid it is given. Both must rank the same plans with the same times.
    py = Optimiser(CalibratedModel(FakeModel(), WeekendCorrection(**CORR)), setup())
    race_py, grid_py = core.race_input(py)
    a = core.call("optimise", race_py, grid_py)["ranked"]
    raw = Optimiser(FakeModel(), setup())
    race, grid = core.race_input(raw)
    race["correction"] = CORR
    b = core.call("optimise", race, grid)["ranked"]
    assert [r["label"] for r in a[:5]] == [r["label"] for r in b[:5]]
    assert np.allclose([r["time"] for r in a[:5]], [r["time"] for r in b[:5]], atol=1e-6)


@needs_engine
def test_uncertainty_with_zero_replicates_matches_planner():
    race, grid = core.race_input(Optimiser(FakeModel(), setup()))
    zero = {"off": {}, "slope": {}, "prog": {}}
    out = core.call("uncertainty", race, grid, replicates=[zero, zero, zero])
    plan = core.call("planner", race, grid)
    best = plan["strategies"][0]["label"]
    assert out["replicates"] == 3
    assert out["labels"][best]["gap_mid"] == 0.0 and out["labels"][best]["best_frac"] == 1.0


@needs_engine
def test_uncertainty_spreads_with_different_replicates():
    race, grid = core.race_input(Optimiser(FakeModel(), setup()))
    reps = [{"off": {}, "slope": {"HARD": s}, "prog": {}} for s in (-0.6, 0.0, 0.6)]
    out = core.call("uncertainty", race, grid, replicates=reps)
    lab = out["labels"]
    assert max(v["gap_hi"] - v["gap_lo"] for v in lab.values()) > 0.5   # refits disagree
    assert abs(sum(v["p_best"] for v in lab.values()) - 1.0) < 1e-6 or all(v["p_best"] == 0 for v in lab.values())


def test_combined_p_best_averages_over_replicates():
    r1 = pd.DataFrame({"strategy": ["M-H", "M-H", "S-H"], "p_best": [0.5, 0.3, 0.2]})
    r2 = pd.DataFrame({"strategy": ["S-H"], "p_best": [1.0]})
    p = combined_p_best([r1, r2])
    assert p["M-H"] == pytest.approx(0.4) and p["S-H"] == pytest.approx(0.6)
