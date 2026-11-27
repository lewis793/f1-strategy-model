"""Paths and physical constants.

The constants are approximations; they are the knobs worth revisiting first if the
model's degradation curves look off.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
OPENF1_CACHE = CACHE_DIR / "openf1"
ARTIFACTS_DIR = ROOT / "artifacts"
LAPS_PATH = ARTIFACTS_DIR / "laps.parquet"
PIT_STOPS_PATH = ARTIFACTS_DIR / "pit_stops.parquet"
EXTRA_LAPS_PATH = ARTIFACTS_DIR / "extra_laps.parquet"
COMPOUNDS_PATH = ROOT / "data" / "compounds.csv"
MODEL_PATH = ARTIFACTS_DIR / "lap_model.json"
MODEL_META_PATH = ARTIFACTS_DIR / "lap_model_meta.json"
SC_MODEL_PATH = ARTIFACTS_DIR / "sc_model.json"
EVAL_DIR = ARTIFACTS_DIR / "evaluation"
OVERTAKE_PATH = ARTIFACTS_DIR / "overtake_model.json"
SCORECARD_PATH = ARTIFACTS_DIR / "scorecard.parquet"
UNDERCUTS_PATH = ARTIFACTS_DIR / "undercuts.parquet"
EVENTS_PATH = ARTIFACTS_DIR / "events.parquet"

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Optional lap-model terms used by default (train / evaluate / web); see f1strat/model.py TERMS.
# The rolling evaluation (python -m f1strat rolling, 40 races, Nov 2026) found no measurable
# gain from "race_prog" or "team" (all within noise; base had the best held-out lap error),
# so the default stays the base model. Both remain available via `train --terms`.
MODEL_TERMS: tuple = ()
WET_COMPOUNDS = ("INTERMEDIATE", "WET")

# Fuel. Lap times are corrected to an empty-tank equivalent so the model sees tyre
# effects rather than fuel burn. Cars are assumed to start with START_FUEL_KG and
# burn it linearly to ~0 over the race distance.
# 2026 regs cut the fuel load substantially (~70 kg vs ~100 kg race starts).
START_FUEL_KG = {2023: 100.0, 2024: 100.0, 2025: 100.0, 2026: 70.0}
DEFAULT_START_FUEL_KG = 100.0
FUEL_EFFECT_S_PER_KG = 0.033

# Lap cleaning thresholds
SLOW_LAP_FACTOR = 1.07          # lap > 107% of the driver's race median → traffic/error/incident
NEUTRALISED_FIELD_FACTOR = 1.05  # field-median lap > 105% of race median → SC/VSC/red-flag lap
SC_TAIL_S = 110.0               # neutralised time after "SC in this lap" (covers the restart lap)


def start_fuel_kg(season: int) -> float:
    return START_FUEL_KG.get(int(season), DEFAULT_START_FUEL_KG)


# Team lineages, so a team keeps one identity across rebrands.
TEAM_LINEAGE = {
    "Red Bull Racing": "Red Bull",
    "Red Bull": "Red Bull",
    "RB": "Racing Bulls",
    "Racing Bulls": "Racing Bulls",
    "AlphaTauri": "Racing Bulls",
    "Visa Cash App RB": "Racing Bulls",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Sauber": "Sauber",
    "Audi": "Sauber",
    "Alpine": "Alpine",
    "Aston Martin": "Aston Martin",
    "Ferrari": "Ferrari",
    "Haas F1 Team": "Haas",
    "Haas": "Haas",
    "McLaren": "McLaren",
    "Mercedes": "Mercedes",
    "Williams": "Williams",
    "Cadillac": "Cadillac",
}


def team_key(name: str | None) -> str:
    if not name:
        return "UNKNOWN"
    return TEAM_LINEAGE.get(name, name)
