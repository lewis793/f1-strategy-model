"""Bridge to the Rust strategy engine (``core/``, Python module ``f1core``).

Python owns the lap model: it turns the fitted model into a tyre-delta grid (compound ×
race lap × tyre life). The Rust engine does the strategy maths on that grid (pit-stop DP,
tyre-set assignment, safety-car scenarios and re-planning, race simulation); the same
crate runs in the browser as WebAssembly, so the website and Python give identical answers.

    from f1strat.core import race_input, call
    payload, grid = race_input(optimiser, sc_model)
    result = call("optimise", payload, grid)
"""

from __future__ import annotations

import json

import numpy as np

from .config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG, start_fuel_kg
from .safety import KINDS
from .strategy import Optimiser, mandatory_min_stops

try:  # the compiled extension (cd core/f1core-py && maturin develop --release)
    import f1core as _f1core
except ImportError:  # pragma: no cover - fall back to the pure-Python optimiser
    _f1core = None


def available() -> bool:
    return _f1core is not None


def sc_params(sc, circuit: str) -> dict:
    """The fitted SC model's parameters for one circuit (what the engine needs)."""
    hz = sc.hazard.get(circuit, sc.global_hazard)
    st = sc.start.get(circuit, sc.global_start)
    return {"hazard": [float(hz.get(k, 0.0)) for k in KINDS], "start": [float(st.get(k, 0.0)) for k in KINDS],
            "duration": [int(sc.duration.get(k, 3)) for k in KINDS],
            "pit_factor": [float(sc.pit_factor.get(k, 0.5)) for k in KINDS],
            "phase_edges": [float(x) for x in getattr(sc, "phase_edges", [])],
            "phase_mult": [float(x) for x in getattr(sc, "phase", [])]}


def race_input(opt: Optimiser, sc=None, sc_scale: float = 1.0, use_sc: bool = True,
               n_seq: int = 12, spread: int = 8, step: int = 2, rows: int = 30) -> tuple[dict, bytes]:
    s = opt.setup
    blocks, specs, off = [], {}, 0
    for c in opt.compounds:
        g = np.nan_to_num(np.asarray(opt.grid[c], dtype=np.float64), nan=0.0)
        specs[c] = {"offset": off, "rows": int(g.shape[0]), "cols": int(g.shape[1])}
        blocks.append(g.ravel())
        off += g.size
    payload = {
        "total": opt.N, "pit_loss": float(s.pit_loss),
        "min_stops": int(max(s.min_stops, mandatory_min_stops(s.circuit, s.season))), "max_stops": int(s.max_stops),
        "min_stint": int(s.min_stint), "limits": {c: int(opt.limits[c]) for c in opt.compounds}, "grids": specs,
        "inventory": None if s.inventory is None else {c: [int(a) for a in s.inventory.ages(c)] for c in DRY_COMPOUNDS},
        "start_tyre_age": int(s.start_tyre_age), "fuel_start_kg": float(start_fuel_kg(s.season)),
        "fuel_effect": float(FUEL_EFFECT_S_PER_KG), "sc": sc_params(sc, s.circuit) if sc is not None else None,
        "sc_scale": float(sc_scale), "use_sc": bool(use_sc and sc is not None),
        "n_seq": n_seq, "spread": spread, "step": step, "rows": rows,
    }
    return payload, np.concatenate(blocks).astype("<f8").tobytes()


def call(op: str, race: dict, grid: bytes, **extra) -> dict:
    if _f1core is None:
        raise RuntimeError("f1core extension not built: cd core/f1core-py && maturin develop --release")
    out = json.loads(_f1core.call(json.dumps({"op": op, "race": race, **extra}), grid))
    if isinstance(out, dict) and out.get("error") and op not in ("planner",):
        raise RuntimeError(out["error"])
    return out


def merge_corrections(*cs: dict | None) -> dict | None:
    """Sum tyre corrections {off: {c: s}, slope: {c: s}, prog?: {c: s}} (e.g. team terms + a
    race's own correction)."""
    out = {"off": {}, "slope": {}, "prog": {}}
    for c in cs:
        for k in ("off", "slope", "prog"):
            for comp, v in ((c or {}).get(k) or {}).items():
                out[k][comp] = out[k].get(comp, 0.0) + float(v)
    return out if (out["off"] or out["slope"] or out["prog"]) else None


def web_race(meta: dict, *, temp: float, pit_loss: float, inventory: dict | None, sc: dict | None,
             sc_scale: float = 1.0, use_sc: bool = True, max_stops: int = 3, correction: dict | None = None,
             rows: int = 30) -> dict:
    """The engine input the *browser* builds from an exported grid (``engine_grids``):
    Python precomputes views through exactly this path, so site and what-ifs agree."""
    return {"total": meta["total"], "pit_loss": float(pit_loss), "min_stops": meta["min_stops"],
            "max_stops": int(max_stops), "min_stint": 5, "limits": meta["limits"], "grids": meta["grids"],
            "inventory": inventory, "start_tyre_age": 0, "fuel_start_kg": meta["fuel_start_kg"],
            "fuel_effect": meta["fuel_effect"], "temp_x": (float(temp) - 35.0) / 10.0, "correction": correction,
            "sc": sc, "sc_scale": float(sc_scale), "use_sc": bool(use_sc and sc is not None), "rows": rows}
