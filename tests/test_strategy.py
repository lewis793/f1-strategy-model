import itertools

import numpy as np
import pandas as pd
import pytest

from f1strat.strategy import Optimiser, RaceSetup


class FakeModel:
    """Analytic lap model: compound offset + linear degradation + mild evolution."""
    OFFSET = {"SOFT": -0.8, "MEDIUM": 0.0, "HARD": 0.5}
    DEG = {"SOFT": 0.12, "MEDIUM": 0.06, "HARD": 0.03}

    def predict_delta(self, df: pd.DataFrame) -> np.ndarray:
        off = df["Compound"].map(self.OFFSET).to_numpy()
        deg = df["Compound"].map(self.DEG).to_numpy()
        return off + deg * df["TyreLife"].to_numpy() - 0.5 * df["RaceProgress"].to_numpy()

    def tyre_life_limit(self, circuit, compound, season=None):
        return {"SOFT": 18, "MEDIUM": 28, "HARD": 40}[compound]


def brute_force(opt: Optimiser, seq):
    N, best = opt.N, None
    for cuts in itertools.combinations(range(1, N), len(seq) - 1):
        bounds = (0,) + cuts + (N,)
        stints = [(c, bounds[i + 1] - bounds[i]) for i, c in enumerate(seq)]
        if any(n < opt.setup.min_stint for _, n in stints):
            continue
        age = [opt.setup.start_tyre_age] + [0] * (len(seq) - 1)
        if any(a + n > opt.limits[c] for (c, n), a in zip(stints, age)):
            continue
        t = opt.evaluate(stints).time
        if best is None or t < best:
            best = t
    return best


@pytest.mark.parametrize("seq", [("MEDIUM", "HARD"), ("SOFT", "MEDIUM", "HARD"), ("HARD", "SOFT"),
                                 ("SOFT", "HARD", "SOFT")])
@pytest.mark.parametrize("start_age", [0, 3])
def test_dp_matches_brute_force(seq, start_age):
    setup = RaceSetup(circuit="X", season=2024, total_laps=44, pit_loss=21.0, start_tyre_age=start_age,
                      stint_slack=1.0)
    opt = Optimiser(FakeModel(), setup)
    dp = opt.best_for_sequence(seq)
    bf = brute_force(opt, seq)
    if bf is None:
        assert dp is None
    else:
        assert dp is not None
        assert dp.time == pytest.approx(bf, abs=1e-9)
        # stints are contiguous and cover the race
        assert dp.stints[0][1] == 1 and dp.stints[-1][2] == 44
        for (_, _, e), (_, s, _) in zip(dp.stints, dp.stints[1:]):
            assert s == e + 1


def test_rules_enforced():
    setup = RaceSetup(circuit="X", season=2024, total_laps=57, pit_loss=22.0, stint_slack=1.0)
    ranked = Optimiser(FakeModel(), setup).optimise()
    assert not ranked.empty
    for _, r in ranked.iterrows():
        comps = [c for c, _, _ in r["stints"]]
        assert len(set(comps)) >= 2
        for c, s, e in r["stints"]:
            assert e - s + 1 >= setup.min_stint
            assert e - s + 1 <= FakeModel().tyre_life_limit("X", c)
    assert ranked["gap"].iloc[0] == 0
    assert ranked["gap"].is_monotonic_increasing


def test_pit_loss_shifts_stop_count():
    cheap = Optimiser(FakeModel(), RaceSetup("X", 2024, 57, pit_loss=5.0, stint_slack=1.0)).optimise()
    dear = Optimiser(FakeModel(), RaceSetup("X", 2024, 57, pit_loss=40.0, stint_slack=1.0)).optimise()
    assert cheap.iloc[0]["stops"] >= dear.iloc[0]["stops"]


def test_pirelli_stint_cap_forces_two_stops_at_lusail_2026():
    from f1strat.strategy import stint_cap
    assert stint_cap("Lusail", 2026) == 27 and stint_cap("Lusail", 2024) is None
    opt = Optimiser(FakeModel(), RaceSetup("Lusail", 2026, 57, 22.0))
    assert max(opt.limits.values()) <= 27
    ranked = opt.optimise()
    assert ranked.iloc[0]["plan"].stops >= 2
    for p in ranked["plan"]:
        ages = p.ages or [0] * len(p.stints)
        assert all(a + (e - s + 1) <= 27 for (c, s, e), a in zip(p.stints, ages))
