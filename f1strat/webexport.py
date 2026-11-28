"""Build the web app's data: precomputed JSON for every default view + the Python bundle
the in-browser worker runs for anything custom.

    python -m f1strat web            # -> web/public/data/ (then: cd web && npm run build)

Layout (all small JSON files, fetched on demand and cached by the browser):

    index.json                    races, circuits and their defaults, SC risk table, meta
    planner/{season}-{circuit}.json  default planner result (typical front-runner sets) + field
                                     + model-uncertainty replicates (corrections to the main model)
    inv/{season}-{circuit}.json   every driver's reconstructed tyre sets for that weekend
    replay/{session_key}.json     race laps (columns), stints, events, sets, result, winner's picks
    eval.json, insights.json      held-out evaluation, scorecard, undercuts, overtaking
    model/{circuit}.json          tyre curves by season and race progress, pit losses, raw bins
    py/bundle.zip                 f1strat + model artifacts for the Pyodide worker
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, openf1
from .config import DRY_COMPOUNDS
from . import core
from .webapi import clean, engine_grids, field, planner, race_columns

WEB_DATA = config.ROOT / "web" / "public" / "data"
PY_MODULES = ["__init__", "config", "model", "strategy", "tyres", "safety", "racesim", "position", "weekend",
              "dataset", "openf1", "fetch", "evaluate", "webapi", "echarts"]


def slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))


def _dump(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(clean(obj), separators=(",", ":"), allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return len(txt)


def practice_corrections(model, races: pd.DataFrame) -> dict:
    """Per race weekend ("{season}-{circuit}"): the wear-rate correction from that weekend's
    practice long runs (``weekend.fit_practice_wear``), for the planner's practice toggle."""
    from .weekend import fit_practice_wear
    if not config.EXTRA_LAPS_PATH.exists():
        return {}
    ex = pd.read_parquet(config.EXTRA_LAPS_PATH)
    ex = ex[ex["SessionName"].fillna("").str.startswith("Practice")]
    out = {}
    for r in races.itertuples():
        fp = ex[ex["Weekend"] == r.SessionKey]
        if fp.empty:
            continue
        c = fit_practice_wear(model, fp)
        if c.slope:
            out[f"{int(r.Season)}-{slug(r.Circuit)}"] = {
                "off": {}, "slope": {k: round(v, 4) for k, v in c.slope.items()}, "laps": c.n_laps,
                "runs": int(fp.groupby(["SessionKey", "DriverNumber", "Stint"]).ngroups)}
    out.update(upcoming_practice(model, races))
    return out


def upcoming_race(horizon_days: int = 10) -> dict | None:
    """The next race session that hasn't finished yet (within ``horizon_days``), or None
    (also offline / when OpenF1 is unavailable)."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    try:
        sess = openf1.cached_get("sessions", {"year": now.year, "session_name": "Race"}, None)
    except Exception:  # noqa: BLE001
        return None
    nxt = sorted((s for s in sess if not s.get("is_cancelled") and not openf1.session_is_finished(s)
                  and datetime.fromisoformat(s["date_start"]) < now + timedelta(days=horizon_days)),
                 key=lambda s: s["date_start"])
    return nxt[0] if nxt else None


def upcoming_weekend(race: dict) -> list[dict]:
    """Tyre sets so far (from the weekend's finished sessions) and qualifying order per
    driver, for the planner's Driver option before the race."""
    from .tyres import driver_inventories, weekend_sessions
    invs = driver_inventories(race)
    names = {}
    grid = {}
    for s in weekend_sessions(race):
        try:
            for x in openf1.cached_get("drivers", {"session_key": s["session_key"]}, str(s["session_key"])):
                names[int(x["driver_number"])] = (x.get("name_acronym") or str(x["driver_number"]), x.get("team_name") or "")
        except Exception:  # noqa: BLE001
            pass
        if s["session_name"] == "Qualifying":
            try:
                res = openf1.cached_get("session_result", {"session_key": s["session_key"]}, f"result_{s['session_key']}")
                grid = {int(r["driver_number"]): int(r["position"]) for r in res if r.get("position")}
            except Exception:  # noqa: BLE001
                grid = {}
    rows = [{"number": n, "driver": names.get(n, (str(n), ""))[0], "team": names.get(n, ("", ""))[1],
             "grid": grid.get(n), "sets": {c: [int(a) for a in v.ages(c)] for c in DRY_COMPOUNDS}}
            for n, v in invs.items()]
    return sorted(rows, key=lambda r: (r["grid"] is None, r["grid"] or 99, r["number"]))


def upcoming_practice(model, races: pd.DataFrame, horizon_days: int = 10) -> dict:
    """The next race weekend (not run yet): its practice wear correction from the practice
    sessions already finished, so the planner can use it before the race. Needs OpenF1
    (skipped offline or when nothing is coming up)."""
    from .weekend import fit_practice_wear, practice_sessions, weekend_practice
    race = upcoming_race(horizon_days)
    if race is None:
        return {}
    circuit = race["circuit_short_name"]
    hist = races[races["Circuit"] == circuit]
    total = int(hist["Laps"].mode().iloc[0]) if len(hist) else 57
    try:
        done = [s["session_name"] for s in practice_sessions(race)]
        fp = weekend_practice(race, total)
    except Exception:  # noqa: BLE001
        return {}
    if fp.empty:
        return {}
    c = fit_practice_wear(model, fp)
    if not c.slope:
        return {}
    return {f"{int(race['year'])}-{slug(circuit)}": {
        "off": {}, "slope": {k: round(v, 4) for k, v in c.slope.items()}, "laps": c.n_laps,
        "runs": int(fp.groupby(["SessionKey", "DriverNumber", "Stint"]).ngroups), "upcoming": True,
        "sessions": done}}


def build_web_data(out: Path = WEB_DATA, verbose: bool = True, only: set[str] | None = None) -> None:
    from .evaluate import actual_strategies, load_results, pit_loss_lookup, race_result
    from .fetch import finished_races
    from .model import LapModel
    from .position import OvertakeModel
    from .safety import SCModel, events_table
    from .tyres import Inventory, driver_inventories

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    laps = pd.read_parquet(config.LAPS_PATH)
    pits = pd.read_parquet(config.PIT_STOPS_PATH)
    model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
    sc = SCModel.load(config.SC_MODEL_PATH)
    overtake = OvertakeModel.load(config.OVERTAKE_PATH)
    events = pd.read_parquet(config.EVENTS_PATH) if config.EVENTS_PATH.exists() else events_table(laps)
    sessions = {s["session_key"]: s for s in finished_races(sorted(laps["Season"].unique()))}
    do = (lambda k: only is None or k in only)

    def log(msg):
        if verbose:
            print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    # ------------------------------------------------------------------ index
    races = (laps.groupby("SessionKey").agg(Season=("Season", "first"), Circuit=("Circuit", "first"),
                                            Date=("RaceDate", "first"), Laps=("TotalLaps", "first"))
             .sort_values("Date").reset_index())
    circuits = sorted(laps["Circuit"].unique())
    seasons = sorted(int(s) for s in laps["Season"].unique())
    circ_info = {}
    for c in circuits:
        h = laps[laps["Circuit"] == c]
        circ_info[c] = {"laps": int(h["TotalLaps"].mode().iloc[0]),
                        "temp": float(round(h["TrackTemp"].median(), 0)) if h["TrackTemp"].notna().any() else 35.0,
                        "pit_loss": {str(s): round(pit_loss_lookup(pits, c, s), 1) for s in seasons}}
        circ_info[c]["sc"] = {k: v for k, v in sc.summary(c, circ_info[c]["laps"]).items()
                              if k in ("p_any", "p_SC", "p_VSC", "p_RED", "races_observed")}
    last = races.iloc[-1]
    index = {"built": datetime.now(timezone.utc).isoformat(timespec="minutes"),
             "last_race": {"season": int(last["Season"]), "circuit": last["Circuit"],
                           "date": pd.Timestamp(last["Date"]).strftime("%d %b %Y")},
             "seasons": seasons, "circuits": circ_info,
             "races": [{"sk": int(r.SessionKey), "season": int(r.Season), "circuit": r.Circuit,
                        "date": pd.Timestamp(r.Date).strftime("%Y-%m-%d"), "laps": int(r.Laps)} for r in races.itertuples()],
             "typical": {"front": Inventory.typical(True).sets, "midfield": Inventory.typical(False).sets},
             "pit_factor": sc.pit_factor, "compounds": model.compounds,
             "n_races": int(laps["SessionKey"].nunique()),
             "sc_params": {c: core.sc_params(sc, c) for c in circuits},
             "team_corr": {str(s): {t: model.team_correction(t, s)
                                    for t in sorted(laps.loc[laps["Season"] == s, "Team"].dropna().unique())
                                    if any(model.team_correction(t, s).values())}
                           for s in seasons},
             "overtake": {"intercept": overtake.intercept, "b_adv": overtake.b_adv, "b_gap": overtake.b_gap,
                          "lap_noise": overtake.lap_noise, "circuit": overtake.circuit, "season": overtake.season,
                          "start_gaps": overtake.start_gaps(25)}}
    index["practice_corr"] = practice_corrections(model, races)
    _dump(out / "index.json", index)
    log(f"index.json ({len(index['practice_corr'])} weekends with practice calibration)")

    # ------------------------------------------------------------------ weekend inventories
    inv_by = {}
    for r in races.itertuples():
        sess = sessions.get(r.SessionKey)
        try:
            invs = driver_inventories(sess) if sess else {}
        except Exception:  # noqa: BLE001
            invs = {}
        try:
            names = {int(x["driver_number"]): (x["name_acronym"], x.get("team_name") or "")
                     for x in openf1.cached_get("drivers", {"session_key": int(r.SessionKey)}, str(int(r.SessionKey)))}
        except Exception:  # noqa: BLE001
            names = {}
        inv_by[(int(r.Season), r.Circuit)] = [
            {"number": n, "driver": names.get(n, (str(n), ""))[0], "team": names.get(n, ("", ""))[1],
             "sets": {c: [int(a) for a in v.ages(c)] for c in DRY_COMPOUNDS}} for n, v in sorted(invs.items())]
        if do("inv"):
            _dump(out / "inv" / f"{int(r.Season)}-{slug(r.Circuit)}.json", inv_by[(int(r.Season), r.Circuit)])
    nxt = upcoming_race() if do("inv") else None
    if nxt is not None:
        try:
            up = upcoming_weekend(nxt)
            if up:
                _dump(out / "inv" / f"{int(nxt['year'])}-{slug(nxt['circuit_short_name'])}.json", up)
                log(f"upcoming {nxt['year']} {nxt['circuit_short_name']}: tyre sets for {len(up)} drivers"
                    f"{', with qualifying order' if any(r['grid'] for r in up) else ''}")
        except Exception as e:  # noqa: BLE001
            log(f"upcoming weekend skipped: {e}")
    log("inventories")

    # ------------------------------------------------------------------ planner defaults
    if do("planner"):
        from .uncertainty import N_BOOT, bootstrap_models, replicate_corrections
        from .strategy import mandatory_min_stops, stint_cap
        front = Inventory.typical(True).sets
        reps = bootstrap_models(laps, N_BOOT, seed=0, terms=tuple(getattr(model, "terms", ()) or ()))
        log(f"{len(reps)} bootstrap models (model uncertainty)")
        for season in seasons:
            for c in circuits:
                ci = circ_info[c]
                p = planner(model, sc, circuit=c, season=season, total=ci["laps"], pit_loss=ci["pit_loss"][str(season)],
                            track_temp=ci["temp"], inventory=front, max_stops=3, use_sc=True, sc_scale=1.0)
                p["field"] = field(laps, model, c, season)
                eg = engine_grids(model, c, season, ci["laps"])
                p["engine"] = eg["meta"]
                p["replicates"] = replicate_corrections(model, reps, c, season, ci["laps"], ci["temp"])
                p["rules"] = {"stint_cap": stint_cap(c, season), "min_stops": mandatory_min_stops(c, season)}
                (out / "grid").mkdir(parents=True, exist_ok=True)
                (out / "grid" / f"{season}-{slug(c)}.bin").write_bytes(eg["bytes"])
                _dump(out / "planner" / f"{season}-{slug(c)}.json", p)
            log(f"planner {season}")

    # ------------------------------------------------------------------ replays
    if do("replay"):
        for i, r in enumerate(races.itertuples(), 1):
            sk = int(r.SessionKey)
            race = laps[laps["SessionKey"] == sk]
            try:
                result = race_result(sk)
            except Exception:  # noqa: BLE001
                result = {}
            acts = actual_strategies(race)
            acts["pos"] = acts["DriverNumber"].map(result)
            acts["Team"] = acts["Driver"].map(race.groupby("Driver")["Team"].first())
            acts = acts.sort_values("pos", na_position="last")
            ev = events[events["SessionKey"] == sk]
            ev_list = [[int(e.start), int(e.end), e.kind] for e in ev.itertuples(index=False)]
            pl = pit_loss_lookup(pits, r.Circuit, int(r.Season))
            inv = inv_by.get((int(r.Season), r.Circuit), [])
            payload = {"sk": sk, "season": int(r.Season), "circuit": r.Circuit, "total": int(r.Laps),
                       "pit_loss": pl, "events": ev_list, "inventories": inv,
                       "drivers": [{"driver": a["Driver"], "number": int(a["DriverNumber"]), "team": a["Team"],
                                    "pos": a["pos"], "strategy": a["strategy"], "pit_laps": a["pit_laps"],
                                    "stints": [[c, int(n)] for c, n in a["stints"]], "ages": a["ages"],
                                    "last_lap": a["last_lap"]} for _, a in acts.iterrows()],
                       "laps": race_columns(race)}
            dry = (race["IsClean"] & race["Compound"].isin(DRY_COMPOUNDS)).sum() >= 200
            if dry:
                payload["engine"] = replay_engine(race, model, sc, overtake, ev_list, pl)
            if len(acts) and dry:
                win = acts.iloc[0]
                sets = next((x["sets"] for x in inv if x["number"] == int(win["DriverNumber"])), None)
                try:
                    payload["picks"] = {win["Driver"]: engine_replay(payload["engine"], index, out, win["Driver"],
                                                                     sets or Inventory.typical(True).sets)}
                except Exception as e:  # noqa: BLE001
                    log(f"  picks failed {r.Circuit}: {e!r}")
            n = _dump(out / "replay" / f"{sk}.json", payload)
            if verbose and i % 10 == 0:
                log(f"replay {i}/{len(races)} ({n / 1e3:.0f} kB last)")

    # ------------------------------------------------------------------ evaluation / insights
    if do("eval"):
        res = load_results(config.EVAL_DIR)
        ev_out = {}
        for k, v in res.items():
            if isinstance(v, pd.DataFrame):
                d = v.reset_index()
                ev_out[k] = {"columns": [str(c) for c in d.columns], "rows": d.astype(object).where(d.notna(), None).values.tolist()}
            else:
                ev_out[k] = v
        roll = config.EVAL_DIR / "rolling" / "summary.parquet"
        if roll.exists():
            ev_out["rolling"] = _records(pd.read_parquet(roll))
        _dump(out / "eval.json", ev_out)
        log("eval.json")
    if do("insights"):
        from .scorecard import team_table
        card = pd.read_parquet(config.SCORECARD_PATH) if config.SCORECARD_PATH.exists() else pd.DataFrame()
        uc = pd.read_parquet(config.UNDERCUTS_PATH) if config.UNDERCUTS_PATH.exists() else pd.DataFrame()
        ins = {"scorecard": _records(card), "undercuts": _records(uc),
               "overtake": {"intercept": overtake.intercept, "b_adv": overtake.b_adv, "b_gap": overtake.b_gap,
                            "circuit": overtake.circuit, "season": overtake.season, "n": overtake.n,
                            "rate": overtake.rate}}
        _dump(out / "insights.json", ins)
        log("insights.json")

    # ------------------------------------------------------------------ wet races
    if do("wet"):
        from .history import WET_LAPS_PATH
        if WET_LAPS_PATH.exists():
            n = _dump(out / "wet.json", wet_data())
            log(f"wet.json ({n // 1024} kB)")

    # ------------------------------------------------------------------ model page
    if do("model"):
        from .strategy import Optimiser, RaceSetup
        for c in circuits:
            total = circ_info[c]["laps"]
            fr = [round(x, 1) for x in np.arange(0.1, 0.95, 0.1)]
            curves = {}
            for season in seasons:
                opt = Optimiser(model, RaceSetup(c, season, total, 22.0))
                curves[str(season)] = {}
                for f in fr:
                    cur = opt.compound_curves(lap=max(1, int(total * f)))
                    curves[str(season)][str(f)] = {comp: g["Delta"].to_numpy() for comp, g in cur.groupby("Compound")}
            raw = {}
            here = laps[(laps["Circuit"] == c) & laps["IsClean"]].copy()
            here["d"] = here["LapTimeFC"] - here.groupby(["SessionKey", "Driver"])["LapTimeFC"].transform("median")
            here["bin"] = (here["TyreLife"] // 3) * 3 + 1.5
            for (season, comp), g in here[here["Compound"].isin(DRY_COMPOUNDS)].groupby(["Season", "Compound"]):
                b = g.groupby("bin")["d"].agg(["median", "size"]).query("size >= 8")
                raw.setdefault(str(int(season)), {})[comp] = {"life": b.index.to_numpy(), "d": b["median"].to_numpy(),
                                                              "n": b["size"].to_numpy()}
            counts = here.groupby(["Season", "Compound"]).agg(laps=("LapTime", "size"), max_life=("TyreLife", "max"))
            _dump(out / "model" / f"{slug(c)}.json", {
                "circuit": c, "total": total, "fractions": fr, "curves": curves, "raw": raw,
                "counts": [{"season": int(s), "compound": comp, "laps": int(v["laps"]), "max_life": int(v["max_life"])}
                           for (s, comp), v in counts.iterrows()],
                "pit_loss": {str(int(s)): g["PitLoss"].to_numpy() for s, g in pits[pits["Circuit"] == c].groupby("Season")}})
        log("model curves")

    # ------------------------------------------------------------------ python bundle
    if do("py"):
        build_py_bundle(out / "py" / "bundle.zip")
        log("py bundle")


def replay_engine(race: pd.DataFrame, model, sc, overtake, ev_list: list, pit_loss: float) -> dict:
    """What the browser needs to re-run a past race: temperature, the race's own tyre
    correction (oracle), the real neutralisations and the real field (pace, stints, gaps)."""
    from .evaluate import ORACLE_PENALTY
    from .racesim import field_from_race
    from .weekend import CalibratedModel, fit_correction
    corr = fit_correction(model, race, penalty=ORACLE_PENALTY)
    oracle = CalibratedModel(model, corr)
    cars = field_from_race(race, oracle, overtake)
    season, circuit = int(race["Season"].iloc[0]), race["Circuit"].iloc[0]
    return {"grid": f"{season}-{slug(circuit)}", "temp": float(race["TrackTemp"].median()), "pit_loss": pit_loss,
            "correction": {"off": corr.off, "slope": corr.slope},
            "windows": [[a, b, sc.pit_factor.get(k, 0.5)] for a, b, k in ev_list], "events": ev_list,
            "field": [{"name": c.name, "pace": c.pace, "stints": [list(x) for x in c.stints], "ages": c.ages,
                       "start_gap": c.start_gap, "team": c.team, "correction": c.corr} for c in cars]}


def engine_replay(eng: dict, index: dict, out: Path, driver: str, sets: dict, runs: int = 150) -> dict:
    """The replay what-if for one driver, through exactly the inputs the browser uses."""
    circuit = index["races"] and next(r["circuit"] for r in index["races"] if f'{r["season"]}-{slug(r["circuit"])}' == eng["grid"])
    meta = json.loads((out / "planner" / f'{eng["grid"]}.json').read_text(encoding="utf-8"))["engine"]
    grid = (out / "grid" / f'{eng["grid"]}.bin').read_bytes()
    scp = index["sc_params"][circuit]
    car = next((c for c in eng["field"] if c["name"] == driver), None)
    team_corr = (car or {}).get("correction")
    race = core.web_race(meta, temp=eng["temp"], pit_loss=eng["pit_loss"], inventory=sets, sc=scp,
                         correction=core.merge_corrections(team_corr))
    oracle = core.web_race(meta, temp=eng["temp"], pit_loss=eng["pit_loss"], inventory=sets, sc=scp,
                           correction=core.merge_corrections(team_corr, eng["correction"]))
    res = core.call("replay", race, grid, oracle=oracle, windows=eng["windows"])
    names = [c["name"] for c in eng["field"]]
    if driver in names and len(names) >= 8 and res.get("best"):
        ov = index["overtake"]
        season = int(eng["grid"].split("-")[0])
        logit = ov["intercept"] + ov["circuit"].get(circuit, 0.0) + ov["season"].get(str(season), 0.0)
        idx = names.index(driver)
        actual = {"label": "actual", "stints": eng["field"][idx]["stints"], "ages": eng["field"][idx]["ages"]}
        plans = [actual, {**res["replanned"], "label": "model pick (re-planned at SC)"},
                 {**res["best"], "label": "best with hindsight (time)"}]
        # grid = race correction only; each car in the field carries its own team correction
        sim_race = core.web_race(meta, temp=eng["temp"], pit_loss=eng["pit_loss"], inventory=sets, sc=scp,
                                 correction=eng["correction"])
        sim = {"race": {**sim_race, "use_sc": False}, "cars": eng["field"], "focus": idx, "plans": plans,
               "overtake": {"logit": logit, "b_adv": ov["b_adv"], "b_gap": ov["b_gap"], "lap_noise": ov["lap_noise"]},
               "events": eng["events"], "runs": runs, "seed": 7}
        res["sim"] = core.call("simulate", sim_race, grid, sim=sim)
    res["driver"] = driver
    return res


def wet_data() -> dict:
    """Everything the wet-races tab shows: per race, lap-by-lap tyre share and pace on each
    tyre type vs dry pace, every slick/wet switch with time gained; plus the overlap laps
    and the leave-one-race-out test of crossover rules."""
    from . import wet
    laps, refs = wet.load()
    races = []
    for sk, r in laps.groupby("SessionKey"):
        circ, season = r["Circuit"].iloc[0], int(r["Season"].iloc[0])
        ref, src = wet.dry_ref(refs, sk, circ, season)
        s = wet.race_summary(r, ref) if np.isfinite(ref) else wet.race_summary(r, np.nan)
        sw = wet.switches(r)
        races.append({
            "key": sk, "race": f"{circ} {season}", "circuit": circ, "season": season, "source": r["Source"].iloc[0],
            "total": int(r["TotalLaps"].iloc[0]), "ref": ref, "ref_src": src,
            "laps": {"lap": s.index.to_numpy(), **{k: s[k].to_numpy() for k in ("share_wet", "wet_pct", "slick_pct", "rain")},
                     "neutral": s["neutral"].astype(bool).to_numpy()},
            "switches": [{"driver": str(x.Driver), "dir": x.dir, "lap": int(x.lap), "main": bool(x.main),
                          "offset": None if pd.isna(x.offset) else int(x.offset),
                          "gain": None if pd.isna(x.gain) else round(float(x.gain), 2)} for x in sw.itertuples()] if len(sw) else [],
            "signals": {d: (None if pd.isna(g["signal"].iloc[0]) else int(g["signal"].iloc[0]))
                        for d, g in sw.groupby("dir")} if len(sw) else {},
            "wet_laps": int(r["wet"].sum()),
        })
    races.sort(key=lambda x: (x["season"], x["race"]))
    p = wet.overlap_points(laps, refs)
    return {"races": races, "overlap": _records(p.drop(columns=["trend_wet"], errors="ignore")),
            "rules": _records(wet.evaluate_rules(p)) if len(p) and p["race"].nunique() >= 4 else _records(pd.DataFrame())}


def _records(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {"columns": [], "rows": []}
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype(str)
    return {"columns": [str(c) for c in d.columns], "rows": d.astype(object).where(d.notna(), None).values.tolist()}


def build_py_bundle(path: Path) -> Path:
    """f1strat sources + the model artifacts the worker loads (zip, extracted in Pyodide)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    root = config.ROOT
    files = [root / "f1strat" / f"{m}.py" for m in PY_MODULES]
    files += [config.MODEL_META_PATH, config.SC_MODEL_PATH, config.OVERTAKE_PATH, config.COMPOUNDS_PATH]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            if f.exists():
                z.write(f, f.relative_to(root).as_posix())
    return path
