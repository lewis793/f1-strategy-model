import numpy as np

from f1strat.position import OvertakeModel
from f1strat.racesim import Car, TyreGrid, compare_strategies, react, simulate
from f1strat.strategy import Optimiser, RaceSetup
from f1strat.tyres import Inventory
from tests.test_strategy import FakeModel

N = 40


def grid():
    return TyreGrid(FakeModel(), "X", 2024, N)


def field(n=6, spread=0.3):
    plan = [("MEDIUM", 1, 20), ("HARD", 21, N)]
    return [Car(f"C{i}", i * spread, plan, [0, 0], 0.8 * i) for i in range(n)]


def test_faster_cars_finish_ahead_without_traffic():
    res = simulate(field(), grid(), "X", 2024, 20.0, OvertakeModel(), runs=50, traffic=False)
    assert np.all(np.diff(res.pos.mean(0)) > 0)


def test_hard_to_pass_keeps_a_faster_car_behind():
    cars = field(2, 0.0)
    cars[0] = Car("slow", 1.0, cars[0].stints, [0, 0], 0.0)
    cars[1] = Car("fast", 0.0, cars[1].stints, [0, 0], 0.5)
    easy = OvertakeModel(intercept=3.0, b_adv=1.0, b_gap=0.0, lap_noise=0.0)
    hard = OvertakeModel(intercept=-30.0, b_adv=0.0, b_gap=0.0, lap_noise=0.0)
    r_easy = simulate(cars, grid(), "X", 2024, 20.0, easy, runs=20)
    r_hard = simulate(cars, grid(), "X", 2024, 20.0, hard, runs=20)
    assert (r_easy.pos[:, 1] == 1).mean() > 0.9         # fast car gets by
    assert (r_hard.pos[:, 1] == 2).all()                # ... or is stuck behind
    assert r_hard.held > 10


def test_react_moves_a_due_stop_to_the_safety_car():
    stints = [("MEDIUM", 1, 20), ("HARD", 21, N)]
    new, _ = react(stints, [0, 0], 15)
    assert new == [("MEDIUM", 1, 15), ("HARD", 16, N)]
    same, _ = react(stints, [0, 0], 5)                  # stop not due yet
    assert same == stints


def test_safety_car_bunches_the_field():
    cars = field(4, 0.5)
    sc = simulate(cars, grid(), "X", 2024, 20.0, OvertakeModel(lap_noise=0.0), events=[(30, 33, "SC")], runs=5)
    green = simulate(cars, grid(), "X", 2024, 20.0, OvertakeModel(lap_noise=0.0), runs=5)
    spread = lambda r: (r.T.max(1) - r.T.min(1)).mean()   # noqa: E731
    assert spread(sc) < spread(green)


def test_compare_uses_common_random_numbers():
    cars = field(5)
    plan = (cars[2].stints, cars[2].ages)
    df = compare_strategies(cars, 2, {"a": plan, "b": plan}, grid(), "X", 2024, 20.0, OvertakeModel(), runs=30)
    assert df["mean_pos"].iloc[0] == df["mean_pos"].iloc[1]


def test_replan_matches_expected_time():
    inv = Inventory({"SOFT": [0, 0], "MEDIUM": [0, 0], "HARD": [0, 0]})
    opt = Optimiser(FakeModel(), RaceSetup("X", 2024, 44, 21.0, stint_slack=1.0, inventory=inv))
    plan = opt.green_strategies()[0]
    scen = {"windows": [(12, 15, 0.5)]}
    exp = opt.expected([plan], [scen])[0, 0]
    rp = opt.replan(plan, scen)
    assert abs(rp.time - exp) < 1e-6
    assert rp.stints[0][1] == 1 and rp.stints[-1][2] == 44
