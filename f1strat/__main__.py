"""Command line entry point:  python -m f1strat <command> ...

    fetch     download & cache OpenF1 race data
    build     build artifacts/laps.parquet and artifacts/pit_stops.parquet
    evaluate  held-out evaluation of the model vs baselines
    train     fit the final model on all data and save it (+ SC and overtaking models)
    insights  team strategy scorecard and undercut table (artifacts/)
    web       precompute the web app's data + engine grids (web/public/data/)
    update    after a session or race: fetch, rebuild, retrain if needed, export, build the site
              (--deploy also publishes it)
    strategy  rank strategies for a race
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import config

DEFAULT_SEASONS = [2023, 2024, 2025, 2026]


def _load_tables():
    if not config.LAPS_PATH.exists():
        sys.exit("No lap table yet, run:  python -m f1strat build")
    return pd.read_parquet(config.LAPS_PATH), pd.read_parquet(config.PIT_STOPS_PATH)


def _training_data(a):
    """Compound table (default on) and extra sprint/practice laps (default off: in the
    held-out evaluation they made strategy picks worse, see README)."""
    from .model import load_compounds
    extra = None
    if getattr(a, "with_extra", False) and config.EXTRA_LAPS_PATH.exists():
        extra = pd.read_parquet(config.EXTRA_LAPS_PATH)
    compounds = {} if getattr(a, "no_compounds", False) else load_compounds()
    return extra, compounds


def cmd_fetch(a):
    from .fetch import fetch_extra, fetch_seasons
    fetch_seasons(a.seasons)
    fetch_extra(a.seasons)


def cmd_build(a):
    from .dataset import build_dataset
    from .dataset import build_extra
    laps, pits = build_dataset(a.seasons)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    laps.to_parquet(config.LAPS_PATH, index=False)
    pits.to_parquet(config.PIT_STOPS_PATH, index=False)
    extra = build_extra(a.seasons)
    extra.to_parquet(config.EXTRA_LAPS_PATH, index=False)
    print(f"extra training laps: {len(extra):,} "
          f"({extra['SessionType'].value_counts().to_dict() if len(extra) else {}})")
    print(f"\n{laps['SessionKey'].nunique()} races, {len(laps):,} laps, {laps['IsClean'].sum():,} clean, "
          f"{len(pits):,} green-flag pit stops")
    print("\nExclusion reasons:")
    print(laps["ExcludeReason"].replace("", "(clean)").value_counts().to_string())


def cmd_evaluate(a):
    from .evaluate import run, save_results
    laps, pits = _load_tables()
    extra, compounds = _training_data(a)
    if a.no_gaps:
        laps = laps.drop(columns=["IntervalAhead"], errors="ignore")
    res = run(laps, pits, n_test=a.test_races, use_practice=not a.no_practice, extra=extra, compounds=compounds)
    if a.no_save:
        return
    save_results(res, config.EVAL_DIR)
    print(f"saved {config.EVAL_DIR}")


def cmd_train(a):
    from .model import LapModel
    from .safety import SCModel, events_table
    laps, pits = _load_tables()
    extra, compounds = _training_data(a)
    terms = tuple(t for t in (a.terms if a.terms is not None else ",".join(config.MODEL_TERMS)).split(",") if t)
    m = LapModel(kind=a.kind, use_team=not a.no_team, terms=terms).fit(laps, verbose=True, extra=extra, compounds=compounds)
    print(f"model terms: {terms or 'none'}")
    m.save(config.MODEL_PATH, config.MODEL_META_PATH)
    print(f"saved {config.MODEL_META_PATH}")
    sc = SCModel.fit(laps, events_table(laps), pits)
    sc.save(config.SC_MODEL_PATH)
    print(f"saved {config.SC_MODEL_PATH}  (pit cost factor {sc.pit_factor}, durations {sc.duration})")
    from .position import OvertakeModel
    om = OvertakeModel.fit(laps, m)
    om.save(config.OVERTAKE_PATH)
    print(f"saved {config.OVERTAKE_PATH}  (pace advantage {om.b_adv:.2f}/s, gap {om.b_gap:.2f}/s, "
          f"lap noise {om.lap_noise:.2f}s)")


def cmd_rolling(a):
    from .fetch import finished_races
    from .rolling import VARIANTS, run
    laps, pits = _load_tables()
    events = pd.read_parquet(config.EVENTS_PATH) if config.EVENTS_PATH.exists() else None
    if events is None:
        from .safety import events_table
        events = events_table(laps)
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    names = a.variants.split(",") if a.variants else list(VARIANTS)
    res = run(laps, pits, events, sessions, variants={n: VARIANTS[n] for n in names}, start=a.start, runs=a.runs)
    out = config.EVAL_DIR / "rolling"
    out.mkdir(parents=True, exist_ok=True)
    for k in ("races", "drivers"):
        res[k].to_parquet(out / f"{k}.parquet", index=False)
    res["summary"].reset_index().to_parquet(out / "summary.parquet", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(res["summary"].T.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"saved {out}")


def cmd_web(a):
    from .webexport import build_web_data
    build_web_data(only=set(a.only.split(",")) if a.only else None)


def cmd_insights(a):
    from .fetch import finished_races
    from .model import LapModel
    from .position import undercut_events
    from .safety import events_table
    from .scorecard import build_scorecard, team_table
    laps, pits = _load_tables()
    model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
    sc = load_sc_model()
    events = events_table(laps)
    events.to_parquet(config.EVENTS_PATH, index=False)
    uc = undercut_events(laps)
    uc.to_parquet(config.UNDERCUTS_PATH, index=False)
    print(f"saved {config.UNDERCUTS_PATH} ({len(uc)} undercut attempts)")
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    card = build_scorecard(laps, pits, model, sc, events, sessions)
    card.to_parquet(config.SCORECARD_PATH, index=False)
    print(f"saved {config.SCORECARD_PATH} ({len(card)} driver-races)")
    with pd.option_context("display.width", 200):
        print(team_table(card, int(card["Season"].max())).to_string(float_format=lambda x: f"{x:.1f}"))


def load_sc_model():
    from .safety import SCModel, events_table
    if config.SC_MODEL_PATH.exists():
        return SCModel.load(config.SC_MODEL_PATH)
    laps, pits = _load_tables()
    sc = SCModel.fit(laps, events_table(laps), pits)
    sc.save(config.SC_MODEL_PATH)
    return sc


def parse_inventory(spec: str, race_session: dict | None):
    """unlimited | front | back | driver:<acronym|number> | 'S=3,3,6 M=0,0 H=0,0'"""
    from .tyres import Inventory, driver_inventories
    if spec == "unlimited":
        return None
    if spec in ("front", "back"):
        return Inventory.typical(spec == "front")
    if spec.startswith("driver:"):
        if race_session is None:
            sys.exit("driver inventories need the race weekend in OpenF1 (check --season/circuit)")
        who = spec.split(":", 1)[1].upper()
        from . import openf1
        drivers = openf1.cached_get("drivers", {"session_key": race_session["session_key"]},
                                    str(race_session["session_key"]))
        num = {d["name_acronym"]: d["driver_number"] for d in drivers}.get(who, who)
        invs = driver_inventories(race_session)
        try:
            return invs[int(num)]
        except (KeyError, ValueError):
            sys.exit(f"no tyre data for driver {who}; known numbers: {sorted(invs)}")
    sets = {}
    full = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}
    for part in spec.split():
        c, ages = part.split("=")
        sets[full[c.upper()]] = [int(x) for x in ages.split(",") if x != ""]
    return Inventory(sets)


def find_race_session(circuit: str, season: int) -> dict | None:
    from . import openf1
    try:
        race = [s for s in openf1.sessions(season, "Race") if s["circuit_short_name"] == circuit]
    except Exception:
        return None
    return race[0] if race else None


def cmd_strategy(a):
    from .evaluate import pit_loss_lookup
    from .model import LapModel
    from .strategy import Optimiser, RaceSetup, by_sequence
    laps, pits = _load_tables()
    model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
    hist = laps[laps["Circuit"] == a.circuit]
    if hist.empty and a.laps is None:
        sys.exit(f"Unknown circuit {a.circuit!r}; known: {sorted(laps['Circuit'].unique())}")
    total = a.laps or int(hist["TotalLaps"].mode().iloc[0])
    race = find_race_session(a.circuit, a.season) if (a.practice or a.tyres.startswith("driver:")) else None
    inv = parse_inventory(a.tyres, race)
    setup = RaceSetup(
        circuit=a.circuit, season=a.season, total_laps=total,
        pit_loss=a.pit_loss or pit_loss_lookup(pits, a.circuit, a.season),
        track_temp=a.track_temp, team=a.team, start_tyre_age=a.start_age, inventory=inv,
        max_stops=a.max_stops, min_stops=a.min_stops,
    )
    if a.practice:
        from .weekend import CalibratedModel, fit_practice_wear, weekend_practice
        if race is None:
            sys.exit(f"No {a.season} race at {a.circuit} in OpenF1")
        fp = weekend_practice(race, total)
        if fp.empty:
            print("No usable practice long runs; using the historical prior only.")
        else:
            corr = fit_practice_wear(model, fp)
            print(f"Weekend calibration from {len(fp)} practice long-run laps:")
            print(corr.summary().to_string(float_format=lambda x: f"{x:+.3f}"))
            model = CalibratedModel(model, corr)
    opt = Optimiser(model, setup)
    sc = None if a.no_sc else load_sc_model()
    ranked = opt.optimise(sc_model=sc, sc_scale=a.sc_scale)
    print(f"{a.circuit} {a.season}: {total} laps, pit loss {setup.pit_loss:.1f}s, tyre-life caps {opt.limits}")
    print(f"tyres: {opt.inv.describe() if inv is not None else 'unlimited new sets'}")
    if sc is not None:
        s = sc.summary(a.circuit, total)
        print(f"neutralisation risk (x{a.sc_scale:g}): P(any)={s['p_any']:.0%}  SC {s['p_SC']:.0%}  "
              f"VSC {s['p_VSC']:.0%}  red {s['p_RED']:.0%}  (from {s['races_observed']} races here)")
        out = by_sequence(ranked).head(a.top)
        out["P(best)"] = (out["p_best"] * 100).round().astype(int).astype(str) + "%"
        out = out[["label", "stops", "pit_laps", "window", "gap", "green_gap", "P(best)"]].rename(
            columns={"label": "strategy", "gap": "exp_gap", "window": "1st-stop window"})
    else:
        out = ranked.head(a.top)[["label", "stops", "pit_laps", "gap"]].rename(columns={"label": "strategy"})
    print("(n) = laps already on a used set; exp_gap = expected time incl. SC/VSC/red risk;"
          " green_gap = if the race stays green")
    print(out.to_string(index=False, float_format=lambda x: f"{x:+.1f}s"))


def cmd_update(a):
    """Everything after a session or race, in order. Stops before publishing unless --deploy."""
    import subprocess
    import time
    from pathlib import Path
    from . import openf1
    from .site import build_site, deploy
    t0 = time.time()

    def step(msg):
        print(f"\n== [{time.time() - t0:5.0f}s] {msg}", flush=True)

    if openf1.OFFLINE:
        sys.exit("update needs OpenF1: unset F1STRAT_OFFLINE")
    try:
        openf1.cached_get("sessions", {"year": DEFAULT_SEASONS[-1], "session_name": "Race"}, None)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"OpenF1 is not answering ({e}); it locks during live sessions, try again after the session")
    before = set(pd.read_parquet(config.LAPS_PATH, columns=["SessionKey"])["SessionKey"].unique())         if config.LAPS_PATH.exists() else set()
    step("fetch new races and weekend sessions")
    cmd_fetch(a)
    step("rebuild lap table")
    cmd_build(a)
    laps = pd.read_parquet(config.LAPS_PATH)
    new = sorted(set(laps["SessionKey"].unique()) - before)
    names = laps[laps["SessionKey"].isin(new)].groupby("SessionKey")[["Season", "Circuit"]].first()
    if new or a.retrain:
        step(f"retrain ({len(new)} new race(s): {', '.join(f'{r.Circuit} {r.Season}' for r in names.itertuples()) or 'forced'})")
        cmd_train(argparse.Namespace(kind="hier", no_team=False, terms=None, with_extra=False, no_compounds=False))
        step("insights (events, undercuts, team scorecard)")
        cmd_insights(a)
    else:
        step("no new races: models unchanged")
    step("export site data and build the site")
    build_site(Path(a.out), data=True, wasm=a.wasm)
    step("tests")
    ok = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=config.ROOT).returncode == 0
    import json
    ix = json.loads((config.ROOT / "web" / "public" / "data" / "index.json").read_text(encoding="utf-8"))
    up = {k: v for k, v in ix.get("practice_corr", {}).items() if v.get("upcoming")}
    print("\n== summary")
    print(f"races in the model: {laps['SessionKey'].nunique()} (new: {len(new)}); last race {ix['last_race']}")
    for k, v in up.items():
        per_lap = ", ".join(f"{c[0]} {s / 10:+.3f}" for c, s in v["slope"].items())
        print(f"upcoming {k}: practice wear vs history {per_lap} s/lap ({', '.join(v.get('sessions', []))})")
        pj = config.ROOT / "web" / "public" / "data" / "planner" / f"{k}.json"
        if pj.exists():
            top = json.loads(pj.read_text(encoding="utf-8"))["strategies"][:3]
            print("  planner (history only): " + "; ".join(f"{t['label']} stops {t['pit_laps']} ({t['gap']:+.1f}s)" for t in top))
    print(f"tests: {'passed' if ok else 'FAILED'}")
    if not a.deploy:
        print(f"site built in {a.out}; not published (run with --deploy to publish)")
        return
    if not ok:
        sys.exit("tests failed: not publishing")
    step("publish to GitHub Pages")
    print("gh-pages", deploy(Path(a.out), f"Site update: {len(new)} new race(s), data {ix['built']}"))


def cmd_site(a):
    from pathlib import Path
    from .site import build_site
    build_site(Path(a.out), data=not a.skip_data, wasm=not a.skip_wasm)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m f1strat")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in (("fetch", cmd_fetch), ("build", cmd_build)):
        s = sub.add_parser(name)
        s.add_argument("--seasons", type=int, nargs="+", default=DEFAULT_SEASONS)
        s.set_defaults(fn=fn)

    s = sub.add_parser("evaluate")
    s.add_argument("--test-races", type=int, default=16)
    s.add_argument("--no-practice", action="store_true", help="skip fetching practice for test races")
    s.add_argument("--with-extra", action="store_true", help="also train on sprint/practice long-run laps")
    s.add_argument("--no-compounds", action="store_true", help="train without Pirelli C-numbers")
    s.add_argument("--no-gaps", action="store_true", help="train without the dirty-air term")
    s.add_argument("--no-save", action="store_true", help="don't overwrite artifacts/evaluation")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("train")
    s.add_argument("--kind", choices=["hier", "xgb"], default="hier")
    s.add_argument("--no-team", action="store_true")
    s.add_argument("--terms", help="comma list of optional model terms (default config.MODEL_TERMS; '' for none)")
    s.add_argument("--with-extra", action="store_true", help="also train on sprint/practice long-run laps")
    s.add_argument("--no-compounds", action="store_true", help="train without Pirelli C-numbers")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("strategy")
    s.add_argument("circuit", help="OpenF1 circuit_short_name, e.g. Sakhir, Silverstone, Monza")
    s.add_argument("--season", type=int, default=2026)
    s.add_argument("--laps", type=int)
    s.add_argument("--pit-loss", type=float)
    s.add_argument("--track-temp", type=float)
    s.add_argument("--team")
    s.add_argument("--start-age", type=int, default=0)
    s.add_argument("--min-stops", type=int, default=1)
    s.add_argument("--max-stops", type=int, default=3)
    s.add_argument("--top", type=int, default=15)
    s.add_argument("--practice", action="store_true",
                   help="calibrate on this weekend's practice long runs (OpenF1)")
    s.add_argument("--tyres", default="front",
                   help="tyre sets: front | back | unlimited | driver:VER | 'S=3,3,6 M=0,0 H=0,0'")
    s.add_argument("--no-sc", action="store_true", help="rank by green-flag time only")
    s.add_argument("--sc-scale", type=float, default=1.0, help="scale the neutralisation risk")
    s.set_defaults(fn=cmd_strategy)

    s = sub.add_parser("rolling", help="rolling-origin evaluation (retrain before every test race)")
    s.add_argument("--variants", help="comma list of model variants (default: all)")
    s.add_argument("--start", default="2025-01-01")
    s.add_argument("--runs", type=int, default=120)
    s.set_defaults(fn=cmd_rolling)

    s = sub.add_parser("web", help="precompute the web app's data (web/public/data)")
    s.add_argument("--only", help="comma list of: inv,planner,replay,eval,insights,model,py")
    s.set_defaults(fn=cmd_web)

    s = sub.add_parser("insights", help="team strategy scorecard and undercut table")
    s.set_defaults(fn=cmd_insights)

    s = sub.add_parser("update", help="after a session or race: fetch, rebuild, retrain if needed, export, build")
    s.add_argument("--seasons", type=int, nargs="+", default=DEFAULT_SEASONS)
    s.add_argument("--retrain", action="store_true", help="retrain even without new races")
    s.add_argument("--wasm", action="store_true", help="also rebuild the WebAssembly engine")
    s.add_argument("--out", default="site")
    s.add_argument("--deploy", action="store_true", help="publish the built site to GitHub Pages if tests pass")
    s.set_defaults(fn=cmd_update)

    s = sub.add_parser("site", help="build the static website (GitHub Pages) into --out")
    s.add_argument("--out", default="site")
    s.add_argument("--skip-data", action="store_true", help="reuse web/public/data")
    s.add_argument("--skip-wasm", action="store_true", help="reuse the built engine")
    s.set_defaults(fn=cmd_site)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
