"""JSON payloads for the web app, the single source of truth for what the site shows.

The same functions run in two places:

* at build time (``python -m f1strat web``) to precompute every default view, and
* in the browser, in a Pyodide web worker, when the user asks for something that was not
  precomputed (other tyre sets, pit loss, SC risk, a race simulation, another driver's
  replay). Later, a live-race server can call them unchanged.

Everything returned is plain JSON (lists, dicts, numbers rounded to 3 dp).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS
from .safety import KINDS
from .strategy import Optimiser, RaceSetup, by_sequence
from .tyres import Inventory


def clean(v):
    """JSON-safe: numpy → python, NaN/inf → None, floats rounded."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v.tolist()]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else round(f, 3)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def _inv(inventory) -> Inventory | None:
    if inventory is None:
        return None
    return Inventory({c: [int(a) for a in v] for c, v in inventory.items() if c in DRY_COMPOUNDS})


# --------------------------------------------------------------------------- planner

GRID_MAX_AGE = 45          # web grids cover sets with up to this many laps already on them


def engine_grids(model, circuit: str, season: int, total: int) -> dict:
    """The tyre grids the browser engine needs for one race: base (35 °C) and the per-10 °C
    term (the model is linear in track temperature), as float64 bytes, plus the race meta."""
    from .config import FUEL_EFFECT_S_PER_KG, start_fuel_kg
    from .strategy import mandatory_min_stops
    inv = Inventory({c: [0, GRID_MAX_AGE] for c in DRY_COMPOUNDS})
    base = Optimiser(model, RaceSetup(circuit, season, total, 20.0, track_temp=35.0, inventory=inv))
    hot = Optimiser(model, RaceSetup(circuit, season, total, 20.0, track_temp=45.0, inventory=inv))
    specs, blocks, off = {}, [], 0
    for c in base.compounds:
        a = np.nan_to_num(base.grid[c], nan=0.0)
        specs[c] = {"offset": off, "rows": int(a.shape[0]), "cols": int(a.shape[1])}
        blocks.append(a.ravel())
        off += a.size
    for c in base.compounds:
        b = np.nan_to_num(hot.grid[c] - base.grid[c], nan=0.0)
        specs[c]["temp_offset"] = off
        blocks.append(b.ravel())
        off += b.size
    meta = {"grids": specs, "limits": {c: int(base.limits[c]) for c in base.compounds},
            "min_stops": int(max(1, mandatory_min_stops(circuit, int(season)))), "total": int(total),
            "fuel_start_kg": float(start_fuel_kg(season)), "fuel_effect": float(FUEL_EFFECT_S_PER_KG)}
    return {"meta": meta, "bytes": np.concatenate(blocks).astype("<f8").tobytes()}


def planner(model, sc, *, circuit: str, season: int, total: int, pit_loss: float, track_temp: float,
            inventory: dict | None = None, max_stops: int = 3, use_sc: bool = True, sc_scale: float = 1.0,
            rows: int = 30) -> dict:
    """Ranked strategies plus everything the planner charts need (Rust engine; the browser
    runs the same engine on the same grid for what-ifs)."""
    from . import core
    if not core.available():
        return planner_py(model, sc, circuit=circuit, season=season, total=total, pit_loss=pit_loss,
                          track_temp=track_temp, inventory=inventory, max_stops=max_stops, use_sc=use_sc,
                          sc_scale=sc_scale, rows=rows)
    inv = _inv(inventory)
    if inv is not None and len(inv.compounds()) < 2:
        return {"error": "Need sets of at least two dry compounds."}
    setup = RaceSetup(circuit, int(season), int(total), float(pit_loss), track_temp=float(track_temp),
                      inventory=inv, max_stops=int(max_stops))
    opt = Optimiser(model, setup)
    race, grid = core.race_input(opt, sc, sc_scale=float(sc_scale), use_sc=use_sc, rows=rows)
    out = core.call("planner", race, grid)
    if out.get("error"):
        return out
    summ = sc.summary(circuit, opt.N)
    out.update({
        "inputs": {"circuit": circuit, "season": season, "total": total, "pit_loss": pit_loss,
                   "track_temp": track_temp, "inventory": inventory, "max_stops": max_stops,
                   "use_sc": use_sc, "sc_scale": sc_scale},
        "compounds": {c: model.compounds.get(f"{season}|{circuit}|{c}") for c in DRY_COMPOUNDS},
        "sc": {"p_any": summ["p_any"], "p_SC": summ["p_SC"], "p_VSC": summ["p_VSC"], "p_RED": summ["p_RED"],
               "races": summ["races_observed"]},
        "pit_factor": sc.pit_factor,
    })
    return clean(out)


def planner_py(model, sc, *, circuit: str, season: int, total: int, pit_loss: float, track_temp: float,
               inventory: dict | None = None, max_stops: int = 3, use_sc: bool = True, sc_scale: float = 1.0,
               rows: int = 30) -> dict:
    """Pure-Python reference version of :func:`planner` (used if the engine isn't built)."""
    inv = _inv(inventory)
    if inv is not None and len(inv.compounds()) < 2:
        return {"error": "Need sets of at least two dry compounds."}
    setup = RaceSetup(circuit, int(season), int(total), float(pit_loss), track_temp=float(track_temp),
                      inventory=inv, max_stops=int(max_stops))
    opt = Optimiser(model, setup)
    ranked = opt.optimise(sc_model=sc if use_sc else None, sc_scale=float(sc_scale))
    if ranked.empty:
        return {"error": "No feasible strategy with these tyre sets."}
    seqs = by_sequence(ranked) if use_sc else ranked.drop_duplicates("label").reset_index(drop=True)
    seqs = seqs.head(rows)
    out_rows = []
    for _, r in seqs.iterrows():
        tr = opt.lap_trace(r["plan"])
        row = {"label": r["label"], "name": r["strategy"], "stops": int(r["stops"]),
               "pit_laps": [int(x) for x in r["pit_laps"]], "stints": [[c, int(s), int(e)] for c, s, e in r["stints"]],
               "ages": [int(a) for a in r["ages"]], "gap": float(r["gap"]),
               "trace": {"delta": tr["Delta"].to_numpy(), "fuel": tr["FuelEffect"].to_numpy()}}
        if use_sc:
            row.update({"green_gap": float(r["green_gap"]), "p_best": float(r["p_best"]), "window": r["window"],
                        "scenario_times": np.asarray(r["scenario_times"])})
        if len(r["stints"]) == 2:
            (c1, _, _), (c2, _, _) = r["stints"]
            cur = opt.one_stop_curve(c1, c2, ages=tuple(r["ages"]))
            cur = cur[np.isfinite(cur["time"])]
            if len(cur):
                row["window_curve"] = {"lap": cur["pit_lap"].to_numpy(), "s": (cur["time"] - cur["time"].min()).to_numpy()}
        out_rows.append(row)
    scen = [{"kind": s["kind"], "start": s["start"], "weight": s["weight"]} for s in ranked.attrs.get("scenarios", [])]
    N = opt.N
    deg_laps = sorted({int(x) for x in np.linspace(1, N, 11).round()})
    deg = {c: {} for c in opt.compounds}
    for lap in deg_laps:
        cur = opt.compound_curves(lap=lap)
        for c, g in cur.groupby("Compound"):
            deg[c][str(lap)] = g["Delta"].to_numpy()
    hz = sc.lap_hazard(circuit, N, sc_scale)
    tot = sum(hz.values())
    surv = np.cumprod(np.r_[1.0, 1 - tot[1:]])
    hazard = {k: (hz[k][1:] * surv[:-1] * 100) for k in KINDS}
    summ = sc.summary(circuit, N)
    cn = {c: model.compounds.get(f"{season}|{circuit}|{c}") for c in DRY_COMPOUNDS}
    return clean({
        "inputs": {"circuit": circuit, "season": season, "total": total, "pit_loss": pit_loss,
                   "track_temp": track_temp, "inventory": inventory, "max_stops": max_stops,
                   "use_sc": use_sc, "sc_scale": sc_scale},
        "limits": opt.limits, "compounds": cn, "sc": {"p_any": summ["p_any"], "p_SC": summ["p_SC"],
                                                     "p_VSC": summ["p_VSC"], "p_RED": summ["p_RED"],
                                                     "races": summ["races_observed"]},
        "pit_factor": sc.pit_factor, "strategies": out_rows, "scenarios": scen,
        "deg": {"laps": deg_laps, "curves": deg}, "hazard": hazard,
    })


# --------------------------------------------------------------------------- field / simulation

def field(laps: pd.DataFrame, model, circuit: str, season: int) -> dict:
    """Who is in the field and how fast: this race if it was run, else the latest race."""
    from .evaluate import actual_strategies
    from .racesim import race_paces, stints_from_lengths
    here = laps[(laps["Circuit"] == circuit) & (laps["Season"] == season)]
    if len(here):
        race, src = here, f"measured in this race ({season} {circuit})"
    else:
        pool = laps[laps["Season"] == season] if (laps["Season"] == season).any() else laps
        sk = pool.sort_values("RaceDate")["SessionKey"].iloc[-1]
        race = laps[laps["SessionKey"] == sk]
        src = f"from the latest race ({int(race['Season'].iloc[0])} {race['Circuit'].iloc[0]})"
    n = int(race["TotalLaps"].iloc[0])
    full = race.groupby("Driver")["LapNumber"].max() >= 0.9 * n
    pace = race_paces(race, model)
    pace = pace[pace.index.isin(full[full].index)].sort_values()
    teams = race.groupby("Driver")["Team"].first()
    actual = {}
    if len(here):
        for _, a in actual_strategies(here).iterrows():
            if all(c in DRY_COMPOUNDS for c, _ in a["stints"]):
                actual[a["Driver"]] = {"stints": [[c, s, e] for c, s, e in stints_from_lengths(a["stints"], int(total_of(here)))],
                                       "ages": [int(x) for x in a["ages"]]}
    return clean({"source": src, "this_race": bool(len(here)),
                  "drivers": [{"driver": d, "team": str(teams.get(d, "")), "pace": float(p)} for d, p in pace.items()],
                  "actual": actual})


def total_of(race: pd.DataFrame) -> int:
    return int(race["TotalLaps"].iloc[0])


@lru_cache(maxsize=16)
def _tyre_grid(model_id: int, circuit: str, season: int, total: int, temp: float):
    from .racesim import TyreGrid
    return TyreGrid(_MODELS[model_id], circuit, season, total, temp)


_MODELS: dict[int, object] = {}


def tyre_grid(model, circuit, season, total, temp):
    _MODELS[id(model)] = model
    return _tyre_grid(id(model), circuit, int(season), int(total), round(float(temp), 1))


def simulate(model, sc, overtake, *, circuit: str, season: int, total: int, track_temp: float, pit_loss: float,
             strategies: list[dict], field_info: dict, me: str, start: int, mode: str, candidates: list[str],
             runs: int = 150, use_sc: bool = True, sc_scale: float = 1.0, seed: int = 7) -> dict:
    """Simulate the field with ``me`` on each candidate strategy (common random numbers)."""
    from .racesim import Car, compare_strategies
    drivers = [d["driver"] for d in field_info["drivers"]]
    pace = {d["driver"]: d["pace"] for d in field_info["drivers"]}
    team = {d["driver"]: d["team"] for d in field_info["drivers"]}
    gaps = overtake.start_gaps(len(drivers))
    others = [d for d in drivers if d != me]
    order = others[:start - 1] + [me] + others[start - 1:]
    top = strategies[:6]
    w = np.exp(-np.clip([s["gap"] for s in top], 0, None) / 3.0)
    rng = np.random.default_rng(11)
    actual = field_info.get("actual", {}) if mode == "actual" else {}
    cars = []
    for k, d in enumerate(order):
        if d in actual:
            st_, ag = actual[d]["stints"], actual[d]["ages"]
        else:
            j = 0 if mode != "mix" else int(rng.choice(len(top), p=w / w.sum()))
            st_, ag = top[j]["stints"], top[j]["ages"]
        cars.append(Car(d, float(pace[d]), [tuple(x) for x in st_], list(ag), float(gaps[k]), team[d]))
    by_label = {s["label"]: s for s in strategies}
    plans = {lab: ([tuple(x) for x in by_label[lab]["stints"]], list(by_label[lab]["ages"]))
             for lab in candidates if lab in by_label}
    tg = tyre_grid(model, circuit, season, total, track_temp)
    df = compare_strategies(cars, order.index(me), plans, tg, circuit, int(season), float(pit_loss), overtake,
                            sc_model=sc if use_sc else None, runs=int(runs), seed=seed, sc_scale=float(sc_scale))
    return _sim_out(df, order.index(me), time_only={s["label"]: s["gap"] for s in strategies})


def _sim_out(df: pd.DataFrame, idx: int, time_only: dict | None = None) -> dict:
    keys = ("strategy", "label", "mean_pos", "median_pos", "p10", "p90", "p_win", "p_podium", "p_points", "time",
            "pos", "passes", "lap_p10", "lap_p50", "lap_p90")
    rows = [{**{k: r[k] for k in keys}, "time_only": (time_only or {}).get(r["strategy"])} for _, r in df.iterrows()]
    return clean({"rows": rows})


# --------------------------------------------------------------------------- replay

REPLAY_COLS = ["SessionKey", "Season", "Circuit", "TotalLaps", "DriverNumber", "Driver", "Team", "LapNumber",
               "RaceProgress", "LapTimeFC", "Compound", "Stint", "TyreLife", "TyreAgeAtStart", "TrackTemp",
               "IsClean", "IsNeutralised", "IsPitInLap", "IsPitOutLap", "IntervalAhead", "GapToLeader", "Position"]


def race_columns(race: pd.DataFrame) -> dict:
    d = race[REPLAY_COLS].copy()
    d["GapToLeader"] = pd.to_numeric(d["GapToLeader"], errors="coerce")
    d["IntervalAhead"] = pd.to_numeric(d["IntervalAhead"], errors="coerce")
    return clean({c: d[c].tolist() for c in REPLAY_COLS})


def race_frame(cols: dict) -> pd.DataFrame:
    d = pd.DataFrame(cols)
    for c in ("IsClean", "IsNeutralised", "IsPitInLap", "IsPitOutLap"):
        d[c] = d[c].astype(bool)
    for c in ("LapTimeFC", "TyreLife", "TyreAgeAtStart", "TrackTemp", "IntervalAhead", "GapToLeader", "Position",
              "RaceProgress", "Stint"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def replay_picks(model, sc, overtake, race: pd.DataFrame, events: list, pit_loss: float, driver: str,
                 inventory: dict, sim: bool = True, runs: int = 150) -> dict:
    """The model's pre-race pick and the hindsight best for one driver, and (optionally)
    where each would have finished against the real field."""
    from .evaluate import ORACLE_PENALTY, react_plan
    from .racesim import compare_strategies, field_from_race, TyreGrid
    from .weekend import CalibratedModel, fit_correction
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    total = int(race["TotalLaps"].iloc[0])
    temp = float(race["TrackTemp"].median())
    inv = _inv(inventory) or Inventory.typical(True)
    opt = Optimiser(model, RaceSetup(circuit, season, total, pit_loss, track_temp=temp, inventory=inv))
    pre = by_sequence(opt.optimise(sc_model=sc)).iloc[0]["plan"]
    oracle = CalibratedModel(model, fit_correction(model, race, penalty=ORACLE_PENALTY))
    o_opt = Optimiser(oracle, RaceSetup(circuit, season, total, pit_loss, track_temp=temp, inventory=inv))
    wins = [(int(a), int(b), sc.pit_factor.get(k, 0.5)) for a, b, k in events]
    best = o_opt.hindsight_best({"windows": wins})
    out = {"driver": driver,
           "pre": {"label": pre.label, "stints": [list(x) for x in pre.stints], "ages": pre.ages},
           "best": {"label": best.label, "stints": [list(x) for x in best.stints], "ages": best.ages} if best else None}
    if sim:
        cars = field_from_race(race, oracle, overtake)
        names = [c.name for c in cars]
        if driver in names and len(cars) >= 8 and best is not None:
            idx = names.index(driver)
            rp = react_plan(o_opt, pre, wins)
            plans = {"actual": (cars[idx].stints, cars[idx].ages),
                     "model pick (re-planned at SC)": (rp.stints, rp.ages),
                     "best with hindsight (time)": (best.stints, best.ages)}
            tg = TyreGrid(oracle, circuit, season, total, temp)
            df = compare_strategies(cars, idx, plans, tg, circuit, season, pit_loss, overtake, sc_model=sc,
                                    events=[tuple(e) for e in events], runs=runs,
                                    seed=int(race["SessionKey"].iloc[0]) % 10_000)
            out["sim"] = _sim_out(df, idx)
    return clean(out)


# --------------------------------------------------------------------------- worker entry points

class Engine:
    """Loaded once in the web worker (or a server): model + SC + overtaking models."""

    def __init__(self, root: str | None = None):
        from . import config
        from .model import LapModel
        from .position import OvertakeModel
        from .safety import SCModel
        self.model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
        self.sc = SCModel.load(config.SC_MODEL_PATH)
        self.overtake = OvertakeModel.load(config.OVERTAKE_PATH)

    def planner(self, **kw) -> dict:
        return planner(self.model, self.sc, **kw)

    def simulate(self, **kw) -> dict:
        return simulate(self.model, self.sc, self.overtake, **kw)

    def replay(self, cols: dict, events: list, pit_loss: float, driver: str, inventory: dict, **kw) -> dict:
        return replay_picks(self.model, self.sc, self.overtake, race_frame(cols), events, pit_loss, driver,
                            inventory, **kw)
