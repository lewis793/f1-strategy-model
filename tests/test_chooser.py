import numpy as np

from f1strat.chooser import choose_by_position, field_samples, rival_options
from f1strat.position import OvertakeModel
from f1strat.strategy import Optimiser, RaceSetup
from f1strat.tyres import Inventory
from tests.test_racesim import N, field, grid
from tests.test_strategy import FakeModel


def ranked():
    setup = RaceSetup("X", 2024, N, 20.0, inventory=Inventory.typical(True))
    return Optimiser(FakeModel(), setup).optimise()


def test_keeps_time_pick_unless_position_gain_is_clear():
    r = ranked()
    out = choose_by_position(r, field(), 3, grid(), "X", 2024, 20.0, OvertakeModel(), min_gain=99.0,
                             runs_screen=20, runs_final=40)
    assert out["plan"].stints == r.iloc[0]["plan"].stints     # impossible threshold: never switches
    assert len(out["table"]) >= 2 and out["table"]["mean_pos"].between(1, 6).all()


def test_field_samples_vary_rivals_but_not_the_focus_car():
    cars = field()
    r = ranked()
    opts = {c.name: rival_options(r) for c in cars}
    fs = field_samples(cars, 2, opts, n=6, seed=1)
    assert all(f[2] == cars[2] for f in fs)                   # focus car untouched
    rival_stints = {tuple(map(tuple, f[0].stints)) for f in fs}
    assert len(rival_stints) > 1                              # rivals differ between samples
    for f in fs:
        for c in f:
            assert c.stints[0][1] == 1 and c.stints[-1][2] == N          # still a full race
            assert all(s[2] - s[1] >= 2 for s in c.stints)               # no tiny stints
            assert all(a[2] + 1 == b[1] for a, b in zip(c.stints, c.stints[1:]))
    assert np.std([f[0].pace for f in fs]) > 0
