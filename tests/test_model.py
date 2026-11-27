import numpy as np
import pandas as pd
import pytest

from f1strat.model import LapModel
from f1strat.weekend import fit_correction

OFF = {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.4}
DEG = {"SOFT": 0.10, "MEDIUM": 0.05, "HARD": 0.025}


def synthetic_laps(seed=0, circuits=("A", "B", "C"), seasons=(2023, 2024), deg_scale=None):
    """Drivers with very different base pace and different compound mixes."""
    rng = np.random.default_rng(seed)
    rows, sk = [], 0
    for circ in circuits:
        for season in seasons:
            sk += 1
            scale = (deg_scale or {}).get(circ, 1.0)
            for drv in range(12):
                base = 90 + rng.normal(0, 0.8)
                seq = [("SOFT", 15), ("HARD", 35)] if drv % 3 == 0 else \
                      [("MEDIUM", 22), ("HARD", 28)] if drv % 3 == 1 else [("MEDIUM", 25), ("SOFT", 25)]
                lap = 1
                for stint, (c, n) in enumerate(seq, 1):
                    for life in range(1, n + 1):
                        t = base + OFF[c] + scale * DEG[c] * life - 0.4 * lap / 50 + rng.normal(0, 0.25)
                        rows.append(dict(SessionKey=sk, DriverNumber=drv, Circuit=circ, Season=season,
                                         Team="T", Compound=c, TyreLife=life, Stint=stint, LapNumber=lap,
                                         RaceProgress=lap / 50, TrackTemp=35.0, LapTimeFC=t, IsClean=True))
                        lap += 1
    return pd.DataFrame(rows)


def test_hier_recovers_compound_gaps_and_degradation():
    m = LapModel(kind="hier").fit(synthetic_laps())
    q = pd.DataFrame({"Compound": ["SOFT", "MEDIUM", "HARD"] * 2, "TyreLife": [1] * 3 + [21] * 3,
                      "RaceProgress": 0.5, "Circuit": "A", "Season": 2024, "TrackTemp": 35.0})
    p = m.predict_delta(q)
    fresh, worn = p[:3], p[3:]
    # gaps between compounds on fresh tyres (driver pace differences must not leak in)
    assert fresh[1] - fresh[0] == pytest.approx(0.6, abs=0.1)
    assert fresh[2] - fresh[1] == pytest.approx(0.4, abs=0.1)
    # degradation over 20 laps
    for i, c in enumerate(["SOFT", "MEDIUM", "HARD"]):
        assert worn[i] - fresh[i] == pytest.approx(20 * DEG[c], abs=0.15)


def test_weekend_correction_moves_towards_new_evidence():
    hist = synthetic_laps()
    m = LapModel(kind="hier").fit(hist)
    # this weekend the tyres degrade twice as fast at circuit A
    weekend = synthetic_laps(seed=1, circuits=("A",), seasons=(2025,), deg_scale={"A": 2.0})
    corr = fit_correction(m, weekend)
    for c in ("SOFT", "MEDIUM", "HARD"):
        assert corr.slope[c] > 0          # extra degradation detected (s per 10 laps)
    assert corr.slope["SOFT"] > corr.slope["HARD"]


def test_dirty_air_is_separated_from_tyres():
    """Laps stuck behind a car are slower; the model attributes that to traffic, and
    tyre degradation stays unbiased even though traffic is more common early in stints."""
    rng = np.random.default_rng(3)
    df = synthetic_laps()
    early = df["TyreLife"] < 8
    df["IntervalAhead"] = np.where(early & (rng.random(len(df)) < 0.6), 0.3, 3.0)
    df.loc[df["IntervalAhead"] < 1, "LapTimeFC"] += 0.5          # 0.5 s lost in dirty air
    m = LapModel(kind="hier").fit(df)
    coef = m.coefficients()
    assert coef["g:dirty"] * (1.5 - 0.3) / 1.5 == pytest.approx(0.5, abs=0.1)
    q = pd.DataFrame({"Compound": ["MEDIUM", "MEDIUM"], "TyreLife": [1, 21], "RaceProgress": 0.5,
                      "Circuit": "A", "Season": 2024, "TrackTemp": 35.0})
    p = m.predict_delta(q)                                          # clean air assumed
    assert p[1] - p[0] == pytest.approx(20 * DEG["MEDIUM"], abs=0.15)


def test_compound_numbers_share_information_across_circuits():
    """A circuit with little history borrows its soft's behaviour from the C-number."""
    df = synthetic_laps(circuits=("A", "B", "C"))
    # at every circuit the soft is a C5, which degrades extra fast
    df.loc[df["Compound"] == "SOFT", "LapTimeFC"] += 0.05 * df["TyreLife"]
    comps = {f"{s}|{c}|{k}": v for s in (2023, 2024, 2025) for c in ("A", "B", "C", "D")
             for k, v in (("SOFT", "C5"), ("MEDIUM", "C4"), ("HARD", "C3"))}
    m = LapModel(kind="hier").fit(df, compounds=comps)
    m0 = LapModel(kind="hier").fit(df)
    q = pd.DataFrame({"Compound": ["SOFT", "SOFT"], "TyreLife": [1, 21], "RaceProgress": 0.5,
                      "Circuit": "D", "Season": 2024, "TrackTemp": 35.0})     # unseen circuit
    deg_with, deg_without = np.diff(m.predict_delta(q))[0], np.diff(m0.predict_delta(q))[0]
    true = 20 * (DEG["SOFT"] + 0.05)
    assert abs(deg_with - true) <= abs(deg_without - true) + 1e-6
    assert "k:off:A:C5" in m.columns


def test_extra_runs_only_inform_degradation():
    """Practice runs with their own intercepts don't move the compound gaps."""
    races = synthetic_laps()
    runs = synthetic_laps(seed=5, circuits=("A",), seasons=(2024,))
    runs["DriverNumber"] = runs["DriverNumber"] * 100 + runs["Stint"]
    runs["LapTimeFC"] += np.where(runs["Compound"] == "SOFT", 3.0, 0.0)  # e.g. a heavy-fuel soft run
    runs["SessionKey"] += 1000
    a = LapModel(kind="hier").fit(races)
    b = LapModel(kind="hier").fit(races, extra=runs)
    q = pd.DataFrame({"Compound": ["SOFT", "MEDIUM"], "TyreLife": [5, 5], "RaceProgress": 0.5,
                      "Circuit": "A", "Season": 2024, "TrackTemp": 35.0})
    gap_a, gap_b = np.diff(a.predict_delta(q))[0], np.diff(b.predict_delta(q))[0]
    assert gap_b == pytest.approx(gap_a, abs=0.1)
