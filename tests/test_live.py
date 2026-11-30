import pytest

from f1strat import core
from f1strat.strategy import Optimiser, RaceSetup, Strategy
from f1strat.tyres import Inventory
from tests.test_strategy import FakeModel

N = 40
needs_engine = pytest.mark.skipif(not core.available(), reason="Rust engine not built")


def opt():
    return Optimiser(FakeModel(), RaceSetup("X", 2024, N, 20.0, inventory=Inventory.typical(True)))


@needs_engine
def test_live_at_lap_one_finds_the_pre_race_optimum():
    o = opt()
    best = o.optimise().iloc[0]["plan"]
    c0 = best.stints[0][0]
    driven = Strategy([(c0, 1, N)], 0.0, [best.ages[0] if best.ages else 0])
    live = o.live_options(driven, lap=1)
    top = live.iloc[0]["plan"]
    assert top.name == best.name
    assert abs(o.evaluate(top.lengths, top.ages).time - best.time) < 1e-6


@needs_engine
def test_live_mid_race_never_worse_than_sticking_to_the_plan():
    o = opt()
    plan = o.optimise().iloc[0]["plan"]
    lap = plan.stints[0][2] - 3                       # a few laps before the planned stop
    driven = Strategy(plan.stints[:1], 0.0, plan.ages[:1])
    live = o.live_options(driven, lap=lap)
    stick = o.evaluate(plan.lengths, plan.ages).time
    best = live.iloc[0]["plan"]
    assert o.evaluate(best.lengths, best.ages).time <= stick + 1e-6
    assert all(s[1] <= lap <= s[2] or s[2] < lap or s[1] > lap for s in best.stints)
    assert best.stints[0][:2] == plan.stints[0][:2]   # history kept


@needs_engine
def test_live_after_two_compounds_can_run_to_the_end():
    o = opt()
    driven = Strategy([("MEDIUM", 1, 15), ("HARD", 16, N)], 0.0, [0, 0])
    live = o.live_options(driven, lap=30)
    assert "M-H" in set(live["strategy"])             # no more stops is allowed (both compounds used)
    assert all(st.stints[:1] == [("MEDIUM", 1, 15)] for st in live["plan"])
