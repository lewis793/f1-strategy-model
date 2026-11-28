import numpy as np
import pandas as pd

from f1strat import wet


def synthetic_race(n_drivers=6, total=30, switch=[12, 13, 13, 14, 16, 18]):
    """A drying track: everyone starts on inters; slicks become faster from lap 12 on.
    Driver i switches to slicks on lap switch[i] (first lap on slicks = out-lap)."""
    rows, t = [], np.zeros(n_drivers)
    for lap in range(1, total + 1):
        for d in range(n_drivers):
            on_slick = lap >= switch[d]
            inter = 100 + (0 if lap < 12 else 0.5 * (lap - 12))       # inters get slower as it dries
            slick = 110 - 1.2 * lap                                     # slicks get faster, cross at lap ~8-12
            lt = (slick if on_slick else inter) + 0.1 * d + (20 if lap == switch[d] else 0)
            rows.append({"SessionKey": "x", "Season": 2020, "Circuit": "Test", "TotalLaps": total, "DriverNumber": d,
                         "Driver": f"D{d}", "LapNumber": lap, "LapTime": lt,
                         "Compound": "MEDIUM" if on_slick else "INTERMEDIATE", "IsPitInLap": lap == switch[d] - 1,
                         "IsPitOutLap": lap == switch[d], "IsNeutralised": False, "Rainfall": 0.0, "TrackTemp": 25.0,
                         "t": t[d]})
            t[d] += lt
    r = pd.DataFrame(rows)
    r["wet"] = r["Compound"].isin(wet.WET)
    r["slick"] = ~r["wet"]
    return r


def test_switches_found_with_signal_and_gain():
    r = synthetic_race()
    sw = wet.switches(r)
    assert len(sw) == 6 and set(sw["dir"]) == {"to_slick"}
    assert sw["signal"].iloc[0] == 13          # first green lap a slick car beats the inter median
    # switching later on a drying track costs time: gain falls with lap
    s = sw.sort_values("lap")
    assert s["gain"].iloc[0] > s["gain"].iloc[-1]


def test_race_summary_share_and_pace():
    r = synthetic_race()
    s = wet.race_summary(r, ref=90.0)
    assert s.loc[5, "share_wet"] == 1.0 and s.loc[25, "share_wet"] == 0.0
    assert np.isclose(s.loc[5, "wet_pct"], (r[(r.LapNumber == 5)]["LapTime"].median() / 90 - 1) * 100)


def test_dry_ref_prefers_own_race_then_nearest_season():
    refs = pd.DataFrame([{"SessionKey": "a", "Circuit": "X", "Season": 2019, "ref": 80.0, "n": 500},
                         {"SessionKey": "b", "Circuit": "X", "Season": 2022, "ref": 78.0, "n": 500},
                         {"SessionKey": "c", "Circuit": "X", "Season": 2021, "ref": 79.0, "n": 20}])
    assert wet.dry_ref(refs, "a", "X", 2019)[0] == 80.0           # own race has enough dry laps
    assert wet.dry_ref(refs, "c", "X", 2021)[0] == 78.0           # too few dry laps: nearest season (2022)
