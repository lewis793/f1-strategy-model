import numpy as np
import pandas as pd
import pytest

from f1strat import core
from f1strat.live_position import _jitter_future, driven_at, running_at
from f1strat.position import OvertakeModel
from f1strat.racesim import Car, compare_strategies, simulate
from tests.test_racesim import N, field, grid

needs_engine = pytest.mark.skipif(not core.available(), reason="Rust engine not built")


def _laps(stops, total=N, ages=(0, 0, 0), compounds=("MEDIUM", "HARD", "HARD")):
    rows, s = [], 1
    ends = list(stops) + [total]
    for i, e in enumerate(ends):
        for lap in range(s, e + 1):
            rows.append({"LapNumber": lap, "Stint": i + 1, "Compound": compounds[i], "TyreAgeAtStart": ages[i],
                         "IsPitInLap": lap == e and i < len(stops)})
        s = e + 1
    return pd.DataFrame(rows)


def test_driven_at_keeps_history_and_opens_the_current_stint():
    d = _laps([12, 30], ages=(3, 0, 0))
    st = driven_at(d, 20, N)
    assert st.stints == [("MEDIUM", 1, 12), ("HARD", 13, N)]
    assert st.ages == [3, 0]


def test_driven_at_counts_a_stop_at_the_end_of_lap_k_as_committed():
    d = _laps([12, 30])
    st = driven_at(d, 12, N)
    assert st.stints == [("MEDIUM", 1, 12), ("HARD", 13, N)]


def test_running_at():
    assert running_at([(10, 13, 0.5)], 12)
    assert running_at([(10, 13, 0.5)], 9)          # starts on the next lap
    assert not running_at([(10, 13, 0.5)], 20)


def test_jitter_never_moves_a_past_stop():
    rng = np.random.default_rng(0)
    stints = [("MEDIUM", 1, 12), ("HARD", 13, 28), ("HARD", 29, N)]
    for _ in range(50):
        st, _ = _jitter_future(stints, [0, 0, 0], 20, rng)
        assert st[0] == ("MEDIUM", 1, 12)
        assert st[1][2] > 20 and st[2][1] == st[1][2] + 1 and st[2][2] == N


def test_simulation_from_lap_k_ignores_history():
    """From the end of lap k, only later laps count: a different (past) first stop with the
    same tyre state at lap k gives the same result."""
    k = 25
    a = [Car("A", 0.0, [("MEDIUM", 1, 15), ("HARD", 16, N)], [0, 0], 0.0),
         Car("B", 0.0, [("MEDIUM", 1, 15), ("HARD", 16, N)], [0, 0], 30.0)]
    b = [Car("A", 0.0, [("SOFT", 1, 5), ("MEDIUM", 6, 15), ("HARD", 16, N)], [0, 0, 0], 0.0), a[1]]
    ov = OvertakeModel()
    ra = simulate(a, grid(), "X", 2024, 20.0, ov, runs=30, seed=3, first_lap=k)
    rb = simulate(b, grid(), "X", 2024, 20.0, ov, runs=30, seed=3, first_lap=k)
    assert np.allclose(ra.T, rb.T)
    assert (ra.pos[:, 0] == 1).all()               # 30 s ahead with 15 laps to go, same car


@needs_engine
def test_engine_simulation_from_lap_k_matches_gaps():
    cars = field(4, 0.0)
    cars = [Car(c.name, 0.0, c.stints, c.ages, 10.0 * i) for i, c in enumerate(cars)]
    plans = {"same": (list(cars[3].stints), list(cars[3].ages))}
    late = compare_strategies(cars, 3, plans, grid(), "X", 2024, 20.0, OvertakeModel(), runs=40, first_lap=N - 3)
    assert late.loc[0, "mean_pos"] == pytest.approx(4.0)      # 30 s behind, 3 laps left: stays 4th
