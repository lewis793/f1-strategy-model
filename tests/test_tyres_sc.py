import itertools

import numpy as np
import pandas as pd
import pytest

from f1strat import safety
from f1strat.strategy import Optimiser, RaceSetup
from f1strat.tyres import Inventory, _track_sets
from tests.test_strategy import FakeModel


def setup(**kw):
    base = dict(circuit="X", season=2024, total_laps=44, pit_loss=21.0, stint_slack=1.0)
    base.update(kw)
    return RaceSetup(**base)


# ------------------------------------------------------------------ inventory

def test_inventory_limits_sequences():
    inv = Inventory({"SOFT": [3], "MEDIUM": [0], "HARD": [0]})
    ranked = Optimiser(FakeModel(), setup(inventory=inv)).optimise()
    for name in ranked["strategy"]:
        for c in "SMH":
            assert name.split("-").count(c) <= 1, name


def test_used_set_age_applied():
    inv = Inventory({"SOFT": [3], "MEDIUM": [0], "HARD": [0, 0]})
    opt = Optimiser(FakeModel(), setup(inventory=inv))
    st = opt.best_for_sequence(("SOFT", "HARD"))
    assert st.ages == [3, 0]
    trace = opt.lap_trace(st)
    assert trace.iloc[0]["TyreLife"] == 4
    # a used soft is slower than a new one over the same stint
    new = Optimiser(FakeModel(), setup(inventory=Inventory({"SOFT": [0], "HARD": [0]})))
    assert new.best_for_sequence(("SOFT", "HARD")).time < st.time


def test_used_sets_get_shorter_stints():
    """Tyre-life cap counts laps already on the set."""
    inv = Inventory({"SOFT": [6], "MEDIUM": [0], "HARD": [0]})
    opt = Optimiser(FakeModel(), setup(inventory=inv))
    for c, s, e in opt.best_for_sequence(("SOFT", "HARD")).stints:
        if c == "SOFT":
            assert 6 + (e - s + 1) <= FakeModel().tyre_life_limit("X", "SOFT")


def test_track_sets_matches_continued_stints():
    sets = {}
    stints = pd.DataFrame([
        {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 3, "compound": "SOFT", "tyre_age_at_start": 0},
        {"driver_number": 1, "stint_number": 2, "lap_start": 4, "lap_end": 6, "compound": "SOFT", "tyre_age_at_start": 0},
        {"driver_number": 1, "stint_number": 3, "lap_start": 7, "lap_end": 9, "compound": "SOFT", "tyre_age_at_start": 3},
    ])
    _track_sets(stints, sets)
    assert sorted(a for c, a in sets[1]) == [3, 6]


# ------------------------------------------------------------------ safety car

def brute_force(opt, seq, scen):
    N, best = opt.N, None
    for cuts in itertools.combinations(range(1, N), len(seq) - 1):
        bounds = (0,) + cuts + (N,)
        stints = [(c, bounds[i + 1] - bounds[i]) for i, c in enumerate(seq)]
        if any(n < opt.setup.min_stint for _, n in stints):
            continue
        if any(n > opt.limits[c] for c, n in stints):
            continue
        t = opt.evaluate(stints, scen=scen).time
        best = t if best is None or t < best else best
    return best


@pytest.mark.parametrize("seq", [("MEDIUM", "HARD"), ("SOFT", "MEDIUM", "HARD")])
def test_dp_matches_brute_force_under_sc(seq):
    opt = Optimiser(FakeModel(), setup())
    scen = {"windows": [(15, 18, 0.5)]}
    best = None
    for ages in opt._assignments(seq):
        res = opt._solve(1, opt._row(seq[0], ages[0] + 1, 1, 0, scen), list(zip(seq[1:], ages[1:])), scen)
        if res:
            best = res[0] if best is None else min(best, res[0])
    assert best == pytest.approx(brute_force(opt, seq, scen), abs=1e-9)


def test_free_stop_under_red_flag_is_taken():
    opt = Optimiser(FakeModel(), setup())
    best = opt.hindsight_best({"windows": [(20, 21, 0.0)]})
    assert 20 in best.pit_laps


def test_expected_green_scenario_equals_plan_time():
    opt = Optimiser(FakeModel(), setup())
    plans = opt.green_strategies()[:3]
    T = opt.expected(plans, [{"kind": "GREEN", "start": None, "end": None, "pit_factor": 1.0, "weight": 1.0}])
    assert np.allclose(T[:, 0], [p.time for p in plans])


def test_reaction_never_worse_than_sticking_to_plan():
    """Re-planning at the SC can only help versus following the plan blindly."""
    opt = Optimiser(FakeModel(), setup())
    plan = opt.green_strategies()[0]
    scen = {"windows": [(10, 13, 0.5)]}
    react = opt.expected([plan], [scen])[0, 0]
    stick = opt.evaluate(plan.lengths, plan.ages, scen).time
    assert react <= stick + 1e-9


def test_sc_model_scenarios_are_probabilities():
    laps = pd.DataFrame({"SessionKey": [1, 2, 3], "Circuit": ["X", "X", "Y"], "TotalLaps": [50, 50, 60]})
    ev = pd.DataFrame([{"SessionKey": 1, "Season": 2024, "Circuit": "X", "TotalLaps": 50, "kind": "SC", "start": 10, "end": 13},
                       {"SessionKey": 3, "Season": 2024, "Circuit": "Y", "TotalLaps": 60, "kind": "VSC", "start": 1, "end": 2}])
    m = safety.SCModel.fit(laps, ev)
    sc = m.scenarios("X", 50)
    w = np.array([s["weight"] for s in sc])
    assert (w >= 0).all() and w.sum() == pytest.approx(1.0)
    assert 0 < m.p_any("X", 50) < 1


def test_race_events_parsing(monkeypatch):
    msgs = [
        {"date": "2024-01-01T00:00:01", "lap_number": 5, "message": "SAFETY CAR DEPLOYED", "flag": None},
        {"date": "2024-01-01T00:00:02", "lap_number": 8, "message": "SAFETY CAR IN THIS LAP", "flag": None},
        {"date": "2024-01-01T00:00:03", "lap_number": 20, "message": "VIRTUAL SAFETY CAR DEPLOYED", "flag": None},
        {"date": "2024-01-01T00:00:04", "lap_number": 21, "message": "VIRTUAL SAFETY CAR ENDING", "flag": None},
        {"date": "2024-01-01T00:00:05", "lap_number": 30, "message": "RED FLAG", "flag": "RED"},
        {"date": "2024-01-01T00:00:06", "lap_number": 30, "message": "SAFETY CAR DEPLOYED", "flag": None},
        {"date": "2024-01-01T00:00:07", "lap_number": 32, "message": "SAFETY CAR IN THIS LAP", "flag": None},
    ]
    monkeypatch.setattr(safety.openf1, "cached_get", lambda *a, **k: msgs)
    ev = safety.race_events(1, 50)
    assert [(e["kind"], e["start"], e["end"]) for e in ev] == [("SC", 5, 8), ("VSC", 20, 21), ("RED", 30, 32)]


def test_react_plan_knows_only_the_current_neutralisation():
    from f1strat.evaluate import react_plan, realised_time
    from f1strat.strategy import Optimiser, RaceSetup
    from f1strat.tyres import Inventory
    from tests.test_strategy import FakeModel
    opt = Optimiser(FakeModel(), RaceSetup("X", 2024, 50, 20.0, inventory=Inventory.typical(True)))
    plan = opt.optimise().iloc[0]["plan"]
    w1, w2 = (12, 14, 0.5), (35, 38, 0.5)
    step = opt.replan(opt.replan(plan, {"windows": [w1]}), {"windows": [w2]})
    got = react_plan(opt, plan, [w2, w1])                      # order of the list doesn't matter
    assert got.stints == step.stints and got.ages == step.ages
    # timed with both neutralisations, it can't beat the hindsight best
    best = opt.hindsight_best({"windows": [w1, w2]})
    assert realised_time(opt, plan, [w1, w2]) >= best.time - 1e-9
