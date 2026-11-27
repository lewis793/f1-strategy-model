import pandas as pd

from f1strat.dataset import build_session_laps, expand_stints

T0 = pd.Timestamp("2024-03-02T15:00:00Z")


def _session(key, year=2024, circuit="Sakhir"):
    return {"session_key": key, "year": year, "circuit_short_name": circuit, "country_name": "X",
            "date_start": T0.isoformat()}


def _payload(compound_by_stint, n_laps=20, pit_lap=10, lap_time=95.0):
    laps, t = [], T0
    for lap in range(1, n_laps + 1):
        laps.append({"driver_number": 1, "lap_number": lap, "date_start": t.isoformat(),
                     "lap_duration": lap_time + (20 if lap in (pit_lap, pit_lap + 1) else 0),
                     "is_pit_out_lap": lap == pit_lap + 1, "duration_sector_1": None,
                     "duration_sector_2": None, "duration_sector_3": None})
        t += pd.Timedelta(seconds=lap_time)
    stints = [
        {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": pit_lap,
         "compound": compound_by_stint[0], "tyre_age_at_start": 2},
        {"driver_number": 1, "stint_number": 2, "lap_start": pit_lap + 1, "lap_end": n_laps,
         "compound": compound_by_stint[1], "tyre_age_at_start": 0},
    ]
    return {
        "laps": laps, "stints": stints,
        "pit": [{"driver_number": 1, "lap_number": pit_lap, "pit_duration": 22.0}],
        "race_control": [], "weather": [{"date": T0.isoformat(), "track_temperature": 40.0,
                                          "air_temperature": 25.0, "rainfall": 0}],
        "drivers": [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"}],
    }


def test_compounds_never_cross_races():
    """The old notebook joined compounds on (year, driver, lap) → laps got every race's compound."""
    a = build_session_laps(_session(1), _payload(("SOFT", "HARD")))
    b = build_session_laps(_session(2, circuit="Jeddah"), _payload(("MEDIUM", "HARD")))
    assert len(a) == 20 and len(b) == 20                        # no row explosion
    assert set(a.loc[a["LapNumber"] <= 10, "Compound"]) == {"SOFT"}
    assert set(b.loc[b["LapNumber"] <= 10, "Compound"]) == {"MEDIUM"}


def test_tyre_life_and_pit_flags():
    laps = build_session_laps(_session(1), _payload(("SOFT", "HARD")))
    lap = laps.set_index("LapNumber")
    assert lap.loc[1, "TyreLife"] == 3          # used set with 2 laps on it
    assert lap.loc[11, "TyreLife"] == 1
    assert lap.loc[10, "IsPitInLap"] and lap.loc[11, "IsPitOutLap"]
    assert lap.loc[10, "ExcludeReason"] == "pit_in"
    assert lap.loc[11, "ExcludeReason"] == "pit_out"
    assert lap.loc[1, "ExcludeReason"] == "lap1"
    assert lap.loc[5, "IsClean"]
    assert lap.loc[5, "Team"] == "Red Bull"
    # fuel correction makes early laps faster in corrected time
    assert lap.loc[2, "LapTimeFC"] < lap.loc[19, "LapTimeFC"]


def test_safety_car_laps_excluded():
    p = _payload(("SOFT", "HARD"))
    p["race_control"] = [
        {"date": (T0 + pd.Timedelta(seconds=95 * 4 + 10)).isoformat(), "message": "SAFETY CAR DEPLOYED",
         "category": "SafetyCar", "flag": None},
        {"date": (T0 + pd.Timedelta(seconds=95 * 6 + 10)).isoformat(), "message": "SAFETY CAR IN THIS LAP",
         "category": "SafetyCar", "flag": None},
    ]
    laps = build_session_laps(_session(1), p).set_index("LapNumber")
    assert laps.loc[5, "ExcludeReason"] == "sc_vsc_red"
    assert laps.loc[3, "IsClean"]
    assert laps.loc[15, "IsClean"]


def test_expand_stints_missing_end_uses_last_lap():
    st = pd.DataFrame([{"driver_number": 4, "stint_number": 1, "lap_start": 1, "lap_end": None,
                        "compound": "MEDIUM", "tyre_age_at_start": 0}])
    out = expand_stints(st, pd.Series({4: 7}))
    assert out["lap_number"].tolist() == list(range(1, 8))
