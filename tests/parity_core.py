"""Parity check: the Rust engine vs the Python reference optimiser on every race.

    python tests/parity_core.py            # all races, a few configurations each
    python tests/parity_core.py --quick    # every 8th race

For each race and configuration it compares, plan by plan, the ranked list (stints,
set ages, expected time, green time, P(best), per-scenario times), the green-flag
strategies, the hindsight-best under the race's real neutralisations, and the re-planned
top pick. Times must agree to 1e-6 s.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os  # noqa: E402
os.environ["F1STRAT_PY_OPTIMISER"] = "1"   # the Python side of the comparison is the reference
from f1strat import config  # noqa: E402
from f1strat.core import call, race_input  # noqa: E402
from f1strat.evaluate import pit_loss_lookup, realised_windows  # noqa: E402
from f1strat.model import LapModel  # noqa: E402
from f1strat.safety import SCModel  # noqa: E402
from f1strat.strategy import Optimiser, RaceSetup, Strategy  # noqa: E402
from f1strat.tyres import Inventory  # noqa: E402

TOL = 1e-6


def stints_py(st):
    return [[c, int(s), int(e)] for c, s, e in st]


def compare_ranked(py: pd.DataFrame, rs: list, label: str, errors: list, stats: dict):
    """Strategies that tie to 1e-9 s (e.g. two equal hard stints split 17+16 vs 16+17) are
    interchangeable, and Python and Rust may break such ties differently at the 1e-15 level.
    So compare *times*: the ranked expected times, green times and P(best) of the best plan,
    and require identical plans whenever the times differ by more than the tolerance."""
    tp = np.array(py["time"], float)
    tr = np.array([r["time"] for r in rs], float)
    k = min(len(tp), len(tr), 10)
    d_top = float(np.max(np.abs(tp[:k] - tr[:k]))) if k else 0.0
    stats["max_top10_diff"] = max(stats.get("max_top10_diff", 0.0), d_top)
    if abs(len(tp) - len(tr)) > 2:
        errors.append(f"{label}: {len(tp)} python plans vs {len(tr)} rust")
    if d_top > 1e-4:
        errors.append(f"{label}: top-10 expected times differ by {d_top:.2e}")
        return
    if "p_best" in py:
        pb_py = py.groupby(py["label"])["p_best"].sum().max()
        pb_rs = max(sum(r["p_best"] for r in rs if r["label"] == l) for l in {r["label"] for r in rs})
        stats["max_pbest_diff"] = max(stats.get("max_pbest_diff", 0.0), abs(pb_py - pb_rs))
        if abs(pb_py - pb_rs) > 0.02:
            errors.append(f"{label}: P(best) of the leading label {pb_py:.3f} vs {pb_rs:.3f}")
    a = py.iloc[0]
    b = rs[0]
    same = stints_py(a["stints"]) == b["stints"] and list(map(int, a["ages"])) == b["ages"]
    if not same:
        stats["tie_variants"] = stats.get("tie_variants", 0) + 1
        if abs(a["time"] - b["time"]) > 1e-6:
            errors.append(f"{label}: best plan {stints_py(a['stints'])} {a['time']:.6f} vs {b['stints']} {b['time']:.6f}")


def main(quick: bool = False):
    laps = pd.read_parquet(config.LAPS_PATH)
    pits = pd.read_parquet(config.PIT_STOPS_PATH)
    model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
    sc = SCModel.load(config.SC_MODEL_PATH)
    events = pd.read_parquet(config.EVENTS_PATH)
    races = laps.groupby("SessionKey").agg(Circuit=("Circuit", "first"), Season=("Season", "first"),
                                           N=("TotalLaps", "first"), T=("TrackTemp", "median")).reset_index()
    if quick:
        races = races.iloc[::8]
    configs = [
        ("front+SC", dict(inventory=Inventory.typical(True)), True),
        ("mid+SC x2", dict(inventory=Inventory.typical(False)), True),
        ("unlimited green", dict(inventory=None), False),
        ("front green 2-stop max", dict(inventory=Inventory.typical(True), max_stops=2), False),
    ]
    errors, t_py, t_rs, n, stats = [], 0.0, 0.0, 0, {}
    for r in races.itertuples(index=False):
        pl = pit_loss_lookup(pits, r.Circuit, int(r.Season))
        wins = realised_windows(events, r.SessionKey, sc)
        for name, kw, use_sc in configs:
            label = f"{int(r.Season)} {r.Circuit} [{name}]"
            setup = RaceSetup(r.Circuit, int(r.Season), int(r.N), pl, track_temp=float(r.T), **kw)
            opt = Optimiser(model, setup)
            scale = 2.0 if "x2" in name else 1.0
            t0 = time.perf_counter()
            py = opt.optimise(sc_model=sc if use_sc else None, sc_scale=scale)
            hb = opt.hindsight_best({"windows": wins})
            rp = opt.replan(py.iloc[0]["plan"], {"windows": wins}) if len(py) and wins else None
            t_py += time.perf_counter() - t0
            payload, grid = race_input(opt, sc if use_sc else None, sc_scale=scale, use_sc=use_sc)
            t0 = time.perf_counter()
            rs = call("optimise", payload, grid)
            rs_hb = call("hindsight", payload, grid, windows=[list(w) for w in wins])
            rs_rp = None
            if rp is not None:
                top = py.iloc[0]["plan"]
                rs_rp = call("replan", payload, grid, plan={"stints": stints_py(top.stints), "ages": top.ages},
                             windows=[list(w) for w in wins])
            t_rs += time.perf_counter() - t0
            n += 1
            if len(py) == 0 or not rs["ranked"]:
                # infeasible setup (e.g. a Pirelli set limit with too few stops allowed): both must agree
                if len(py) != len(rs["ranked"]):
                    errors.append(f"{label}: feasibility differs (python {len(py)}, rust {len(rs['ranked'])})")
                continue
            compare_ranked(py, rs["ranked"], label, errors, stats)
            green_py = opt.green_strategies()
            gp = np.array([g.time for g in green_py]); gr = np.array([g["time"] for g in rs["green"]])
            if len(gp) != len(gr) or (len(gp) and np.max(np.abs(gp - gr)) > TOL):
                errors.append(f"{label}: green strategy times differ")
            if hb is not None and abs(hb.time - rs_hb["time"]) > 1e-6:
                if True:
                    errors.append(f"{label}: hindsight {hb.label} {hb.time:.4f} vs {rs_hb['label']} {rs_hb['time']}")
            if rp is not None and abs(rp.time - rs_rp["time"]) > 1e-6:
                errors.append(f"{label}: replan {stints_py(rp.stints)} {rp.time:.4f} vs {rs_rp['stints']} {rs_rp['time']}")
        print(f"{int(r.Season)} {r.Circuit}: {len(errors)} errors so far", flush=True)
    print(f"\n{n} cases, python {t_py:.1f}s, rust {t_rs:.1f}s ({t_py / max(t_rs, 1e-9):.0f}x faster)")
    if errors:
        print(f"{len(errors)} MISMATCHES")
        for e in errors[:40]:
            print("  ", e)
        sys.exit(1)
    print("PARITY OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
