"""F1 strategy workbench.   streamlit run app.py

Pages: Planner (rank strategies for a race), Race replay (what happened, and what the
model would have done), Evaluation (held-out results), Model (tyre curves, SC risk).
Charts are Apache ECharts (f1strat/echarts.py): zoom, legend isolate, crosshair, data view
and PNG export happen in the chart itself; chart-specific settings sit in an "Options" popover.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import streamlit as st

from f1strat import config, openf1
from f1strat.evaluate import (ORACLE_PENALTY, actual_strategies, react_plan, load_results, pit_loss_lookup,
                              race_result, realised_windows)
from f1strat.model import LapModel
from f1strat.position import OvertakeModel, undercut_summary
from f1strat.racesim import Car, TyreGrid, compare_strategies, field_from_race, race_paces
from f1strat.safety import KINDS, SCModel, events_table
from f1strat.strategy import ABBR, Optimiser, RaceSetup, Strategy, by_sequence
from f1strat.tyres import Inventory, driver_inventories
from f1strat.echarts import EC, EVENT_COLOR, PALETTE as LINE, show, stint_chart
from f1strat.ui import keep
from f1strat.weekend import CalibratedModel, fit_correction, fit_practice_wear, weekend_practice

warnings.filterwarnings("ignore")
st.set_page_config(page_title="F1 Strategy", layout="wide", initial_sidebar_state="expanded")

COLOR = {"SOFT": "#E8002D", "MEDIUM": "#FFD12E", "HARD": "#E6E6E6",
         "INTERMEDIATE": "#43B02A", "WET": "#0067AD"}
FULL = {v: k for k, v in ABBR.items()}

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 1rem; max-width: 1600px;}
  [data-testid="stMetricValue"] {font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 1.35rem;}
  [data-testid="stMetricLabel"] {opacity: .7;}
  code, .mono {font-family: ui-monospace, Menlo, Consolas, monospace;}
  h1, h2, h3 {letter-spacing: -.01em;}
  .note {opacity: .65; font-size: .85rem;}
  .side-foot {margin-top: 1.6rem; padding-top: .8rem; border-top: 1px solid #262A33; opacity: .55;
              font: 11px/1.6 ui-monospace, Menlo, Consolas, monospace; letter-spacing: .02em;}

  /* page-load entrance: charts rise in with a scan line; metrics and tables fade up */
  @keyframes f1-rise { from {opacity: 0; transform: translateY(14px); filter: blur(3px);}
                       to {opacity: 1; transform: none; filter: none;} }
  @keyframes f1-scan { 0% {transform: translateX(-110%); opacity: 1;} 85% {opacity: 1;}
                       100% {transform: translateX(110%); opacity: 0;} }
  @keyframes f1-fade { from {opacity: 0; transform: translateY(6px);} to {opacity: 1; transform: none;} }
  [data-testid="stEChartsChart"] {position: relative; overflow: hidden;
      animation: f1-rise .7s cubic-bezier(.2,.7,.2,1) both;}
  [data-testid="stEChartsChart"]::after {content: ""; position: absolute; inset: 0; pointer-events: none;
      background: linear-gradient(90deg, transparent 0%, rgba(225,6,0,.0) 35%, rgba(225,6,0,.16) 50%,
                  rgba(225,6,0,.0) 65%, transparent 100%);
      animation: f1-scan 1.1s cubic-bezier(.4,0,.2,1) .15s both;}
  [data-testid="stMetric"], [data-testid="stDataFrame"] {animation: f1-fade .5s ease-out both;}
  [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {animation-delay: 0.06s}
  [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {animation-delay: 0.12s}
  [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {animation-delay: 0.18s}
  [data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] {animation-delay: 0.24s}
  [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"] {animation-delay: 0.30s}
  [data-testid="stColumn"]:nth-child(7) [data-testid="stMetric"] {animation-delay: 0.36s}
  [data-testid="stColumn"]:nth-child(8) [data-testid="stMetric"] {animation-delay: 0.42s}
  @media (prefers-reduced-motion: reduce) {
    [data-testid="stEChartsChart"], [data-testid="stEChartsChart"]::after,
    [data-testid="stMetric"], [data-testid="stDataFrame"] {animation: none !important;}
  }
</style>""", unsafe_allow_html=True)


def options():
    """Chart-specific settings (zoom, legend etc. are inside the chart)."""
    return st.popover("Options", icon=":material/tune:")


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- data

@st.cache_resource(show_spinner="Loading data and model …")
def load_all():
    if not config.LAPS_PATH.exists() or not config.MODEL_META_PATH.exists():
        return None
    laps = pd.read_parquet(config.LAPS_PATH)
    pits = pd.read_parquet(config.PIT_STOPS_PATH)
    model = LapModel.load(config.MODEL_PATH, config.MODEL_META_PATH)
    events = pd.read_parquet(config.EVENTS_PATH) if config.EVENTS_PATH.exists() else events_table(laps)
    sc = SCModel.load(config.SC_MODEL_PATH) if config.SC_MODEL_PATH.exists() else SCModel.fit(laps, events, pits)
    return laps, pits, model, events, sc


@st.cache_data(show_spinner=False, ttl=3600)
def race_session(circuit: str, season: int) -> dict | None:
    try:
        r = [s for s in openf1.sessions(season, "Race") if s["circuit_short_name"] == circuit]
    except Exception:
        return None
    return r[0] if r else None


@st.cache_data(show_spinner="Reconstructing tyre sets from the weekend …")
def weekend_inventories(session_key: int, _session: dict) -> dict[int, dict]:
    try:
        return {k: v.sets for k, v in driver_inventories(_session).items()}
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def weekend_drivers(session_key: int) -> dict[int, str]:
    try:
        d = openf1.cached_get("drivers", {"session_key": session_key}, str(session_key))
        return {int(x["driver_number"]): f"{x['name_acronym']} · {x.get('team_name') or ''}" for x in d}
    except Exception:
        return {}


@st.cache_data(show_spinner="Fetching practice long runs …")
def practice_correction(session_key: int, _session: dict, total: int):
    _, _, model, _, _ = load_all()
    fp = weekend_practice(_session, total)
    if fp.empty:
        return None, 0
    return fit_practice_wear(model, fp), len(fp)


@st.cache_resource(show_spinner="Optimising …", max_entries=32)
def run_optimiser(circuit, season, total, pit_loss, track_temp, inv_key, max_stops, use_sc, sc_scale,
                  practice_key, _correction):
    _, _, model, _, sc = load_all()
    m = CalibratedModel(model, _correction) if _correction is not None else model
    inv = None if inv_key is None else Inventory({c: list(a) for c, a in inv_key})
    setup = RaceSetup(circuit, season, total, pit_loss, track_temp=track_temp, inventory=inv, max_stops=max_stops)
    opt = Optimiser(m, setup)
    ranked = opt.optimise(sc_model=sc if use_sc else None, sc_scale=sc_scale)
    scen = ranked.attrs.get("scenarios", [])
    return opt, ranked, scen


@st.cache_resource(show_spinner="Optimising …", max_entries=64)
def replay_picks(sk: int, driver: str, inv_key: tuple):
    """Model's pre-race pick and the hindsight best for one driver of a past race."""
    laps, pits, model, events, sc = load_all()
    race = laps[laps["SessionKey"] == sk]
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    total = int(race["TotalLaps"].iloc[0])
    inv = Inventory({c: list(v) for c, v in inv_key})
    pl = pit_loss_lookup(pits, circuit, season)
    temp = float(race["TrackTemp"].median())
    opt = Optimiser(model, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
    pre = by_sequence(opt.optimise(sc_model=sc)).iloc[0]["plan"]
    oracle = race_oracle(sk)
    o_opt = Optimiser(oracle, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
    best = o_opt.hindsight_best({"windows": realised_windows(events, sk, sc)})
    return pre, best


@st.cache_resource(show_spinner=False, max_entries=32)
def race_oracle(sk: int):
    """The model corrected to how the tyres actually behaved in a past race."""
    laps, _, model, _, _ = load_all()
    return CalibratedModel(model, fit_correction(model, laps[laps["SessionKey"] == sk], penalty=ORACLE_PENALTY))


@st.cache_data(show_spinner=False)
def eval_results() -> dict:
    res = load_results(config.EVAL_DIR)
    for k, v in list(res.items()):
        if isinstance(v, pd.DataFrame):
            res[k] = v.round(2)
    return res


@st.cache_data(show_spinner=False, max_entries=64)
def season_curves(circuit: str, season: int, total: int, lap: int) -> pd.DataFrame:
    _, _, model, _, _ = load_all()
    return Optimiser(model, RaceSetup(circuit, season, total, 22.0)).compound_curves(lap=lap)


@st.cache_resource(show_spinner=False)
def load_overtake() -> OvertakeModel:
    if config.OVERTAKE_PATH.exists():
        return OvertakeModel.load(config.OVERTAKE_PATH)
    laps, _, model, _, _ = load_all()
    return OvertakeModel.fit(laps, model)


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame | None:
    from pathlib import Path
    return pd.read_parquet(path) if Path(path).exists() else None


@st.cache_resource(show_spinner=False, max_entries=16)
def tyre_grid(circuit: str, season: int, total: int, track_temp: float, oracle_sk: int | None = None) -> TyreGrid:
    model = race_oracle(oracle_sk) if oracle_sk else load_all()[2]
    return TyreGrid(model, circuit, season, total, track_temp)


@st.cache_data(show_spinner=False)
def field_paces(circuit: str, season: int):
    """Pace of each car: this race if it has been run (measured), else the latest race."""
    laps, _, model, _, _ = load_all()
    here = laps[(laps["Circuit"] == circuit) & (laps["Season"] == season)]
    if len(here):
        race, src = here, f"measured in this race ({season} {circuit})"
    else:
        pool = laps[laps["Season"] == season] if (laps["Season"] == season).any() else laps
        sk = pool.sort_values("RaceDate")["SessionKey"].iloc[-1]
        race = laps[laps["SessionKey"] == sk]
        src = f"from the latest race ({int(race['Season'].iloc[0])} {race['Circuit'].iloc[0]})"
    full = race.groupby("Driver")["LapNumber"].max() >= 0.9 * race["TotalLaps"].iloc[0]
    pace = race_paces(race, model)
    pace = pace[pace.index.isin(full[full].index)]
    teams = race.groupby("Driver")["Team"].first()
    df = pd.DataFrame({"Driver": pace.index, "pace": pace.to_numpy(),
                       "Team": teams.reindex(pace.index).to_numpy()}).sort_values("pace").reset_index(drop=True)
    return src, df, int(race["SessionKey"].iloc[0]), bool(len(here))


@st.cache_data(show_spinner="Simulating the race …", max_entries=32)
def run_field_sim(circuit, season, total, track_temp, pit_loss, me_idx, field_key, cand_key, runs, use_sc,
                  sc_scale, events_key=None, oracle_sk=None):
    _, _, _, _, sc = load_all()
    om = load_overtake()
    tg = tyre_grid(circuit, season, total, track_temp, oracle_sk)
    cars = [Car(n, pace, [tuple(x) for x in st_], list(ag), gap, team) for n, pace, st_, ag, gap, team in field_key]
    plans = {lab: ([tuple(x) for x in st_], list(ag)) for lab, st_, ag in cand_key}
    kw = dict(sc_model=sc if (use_sc or events_key is not None) else None, runs=runs, seed=7, sc_scale=sc_scale)
    if events_key is not None:
        kw["events"] = [tuple(e) for e in events_key]
    df = compare_strategies(cars, me_idx, plans, tg, circuit, season, pit_loss, om, **kw)
    return df, sim_detail(df)


def sim_detail(df: pd.DataFrame) -> dict:
    """Per-strategy detail for the charts (running-position arrays padded so index = lap)."""
    def pad(a):
        return np.r_[np.nan, np.nan, np.asarray(a, float)]
    return {r["strategy"]: {"pos": np.asarray(r["pos"]), "lap_p50": pad(r["lap_p50"]), "lap_p10": pad(r["lap_p10"]),
                            "lap_p90": pad(r["lap_p90"]), "passes": r["passes"]} for _, r in df.iterrows()}


def sim_figs(df: pd.DataFrame, detail: dict, total: int, start_pos: int | None = None, highlight=None):
    names = list(df["strategy"])
    box = EC("Finishing position over simulated races", height=360, x_title="", y_title="finishing position",
             y_inverse=True, zoom=None)
    box.box("finish", {n: detail[n]["pos"] for n in names}, points=False)
    box.y[0].update({"minInterval": 1, "scale": True})
    lines = EC("Running position by lap (median; band = 10–90% for the highlighted plan)", height=360,
               x_title="lap", y_title="position", y_inverse=True, x_min=2, x_max=total)
    lines.y[0]["minInterval"] = 1
    x = np.arange(2, total + 1)
    band_for = highlight if highlight in names else names[0]
    for j, n in enumerate(names):
        col = LINE[j % len(LINE)]
        if n == band_for:
            lines.band(n, x, detail[n]["lap_p10"][2:], detail[n]["lap_p90"][2:], col)
        lines.line(n, x, detail[n]["lap_p50"][2:], color=col, step=True)
    if start_pos:
        lines.hline(start_pos, label=f"start P{start_pos}")
    return box, lines


@st.cache_data(show_spinner="Simulating the race …", max_entries=32)
def replay_sim(sk: int, driver: str, inv_key: tuple, runs: int = 150):
    """The real field of a past race, with one driver's strategy swapped (realised safety cars)."""
    laps, pits, model, events, sc = load_all()
    race = laps[laps["SessionKey"] == sk]
    circuit, season = race["Circuit"].iloc[0], int(race["Season"].iloc[0])
    total = int(race["TotalLaps"].iloc[0])
    temp = float(race["TrackTemp"].median())
    pl = pit_loss_lookup(pits, circuit, season)
    oracle = race_oracle(sk)
    om = load_overtake()
    cars = field_from_race(race, oracle, om)
    names = [c.name for c in cars]
    if driver not in names or len(cars) < 8:
        return None
    idx = names.index(driver)
    pre, best = replay_picks(sk, driver, inv_key)
    inv = Inventory({c: list(v) for c, v in inv_key})
    o_opt = Optimiser(oracle, RaceSetup(circuit, season, total, pl, track_temp=temp, inventory=inv))
    wins = realised_windows(events, sk, sc)
    rp = react_plan(o_opt, pre, wins)
    plans = {"actual": (cars[idx].stints, cars[idx].ages), "model pick (re-planned at SC)": (rp.stints, rp.ages),
             "best with hindsight (time)": (best.stints, best.ages)}
    ev = events[events["SessionKey"] == sk]
    ev_list = [(int(e.start), int(e.end), e.kind) for e in ev.itertuples(index=False)]
    tg = tyre_grid(circuit, season, total, temp, sk)
    df = compare_strategies(cars, idx, plans, tg, circuit, season, pl, om, sc_model=sc, events=ev_list,
                            runs=runs, seed=sk % 10_000)
    return df, sim_detail(df)


# --------------------------------------------------------------------------- charts

def hazard_fig(sc: SCModel, circuit: str, total: int, scale: float, cumulative: bool = False) -> EC:
    hz = sc.lap_hazard(circuit, total, scale)
    tot = sum(hz.values())
    surv = np.cumprod(np.r_[1.0, 1 - tot[1:]])
    ec = EC("When the first neutralisation starts", x_title="lap",
            y_title="P(first event by lap) %" if cumulative else "P(first event on lap) %",
            x_cats=None if cumulative else [str(i) for i in range(1, total + 1)], y_scale=False)
    x = np.arange(1, total + 1)
    for k, col in zip(KINDS, ["#FFC800", "#FF8C00", "#E10600"]):
        p = hz[k][1:] * surv[:-1] * 100
        if cumulative:
            s = ec.line(k, x, np.cumsum(p), color=col, area=0.35, width=1)
            s["stack"] = "p"
        else:
            ec.bar(k, x, p, color=col, stack="p")
    return ec


def scenario_fig(chosen: pd.DataFrame, scen: list[dict], total: int, kind: str = "SC") -> EC:
    """Time vs the lap a neutralisation starts, relative to the best plan in that scenario."""
    name = {"SC": "a safety car", "VSC": "a VSC", "RED": "a red flag"}[kind]
    ec = EC(f"If {name} starts on lap k (team re-plans)", height=320, x_title=f"{kind} starts on lap",
            y_title="s behind best", x_min=1, x_max=total)
    T = np.vstack(chosen["scenario_times"].to_numpy())
    idx = [i for i, s_ in enumerate(scen) if s_["kind"] == kind]
    if not idx:
        return ec
    x = [scen[i]["start"] for i in idx]
    ref = T[:, idx].min(axis=0)
    for j, (lab, _) in enumerate(chosen.iterrows()):
        ec.line(lab, x, T[j, idx] - ref, color=LINE[j % len(LINE)])
    return ec


def trace_fig(opt: Optimiser, chosen: pd.DataFrame, fuel: bool = True) -> EC:
    ec = EC("Predicted lap times (fuel + tyres)" if fuel else "Predicted tyre effect per lap", x_title="lap",
            y_title="s vs empty-tank base" if fuel else "tyre effect (s)", x_min=1, x_max=opt.N)
    for j, (lab, r) in enumerate(chosen.iterrows()):
        tr = opt.lap_trace(r["plan"])
        y = (tr["Delta"] + (tr["FuelEffect"] if fuel else 0)).to_numpy()
        col = LINE[j % len(LINE)]
        ec.line(lab, tr["LapNumber"], y, color=col)
        p = tr["PitAfter"].to_numpy()
        if p.any():
            ec.scatter(lab, tr["LapNumber"][p], y[p], color=col, symbol="triangle", size=10, opacity=1,
                       labels=[f"pit after lap {k}" for k in tr["LapNumber"][p]])
    return ec


def gap_fig(opt: Optimiser, chosen: pd.DataFrame, ref_label: str | None = None) -> EC:
    """Race-trace style: cumulative time vs a reference strategy (green race)."""
    cum = {}
    for lab, r in chosen.iterrows():
        tr = opt.lap_trace(r["plan"])
        cum[lab] = np.cumsum(tr["Delta"].to_numpy() + np.where(tr["PitAfter"], opt.setup.pit_loss, 0.0))
    ref_label = ref_label if ref_label in cum else chosen.index[0]
    ec = EC("Race trace (green race)", x_title="lap", y_title=f"s ahead of {ref_label}", x_min=1, x_max=opt.N)
    for j, (lab, c_) in enumerate(cum.items()):
        ec.line(lab, np.arange(1, len(c_) + 1), -(c_ - cum[ref_label]), color=LINE[j % len(LINE)])
    ec.hline(0)
    return ec


def window_fig(opt: Optimiser, chosen: pd.DataFrame) -> EC:
    ec = EC("One-stop pit window (green race)", x_title="pit lap", y_title="s vs best pit lap", y_min=0,
            y_max=20, x_min=1, x_max=opt.N)
    done = set()
    for j, (lab, r) in enumerate(chosen.iterrows()):
        if len(r["stints"]) != 2:
            continue
        (c1, _, _), (c2, _, _) = r["stints"]
        key = (c1, c2, tuple(r["ages"]))
        if key in done:
            continue
        done.add(key)
        cur = opt.one_stop_curve(c1, c2, ages=tuple(r["ages"]))
        cur = cur[np.isfinite(cur["time"])]
        if not cur.empty:
            ec.line(lab, cur["pit_lap"], cur["time"] - cur["time"].min(), color=LINE[j % len(LINE)])
    return ec


def deg_fig(opt: Optimiser, lap: int | None = None) -> EC:
    lap = lap or opt.N // 2
    cur = opt.compound_curves(lap=lap)
    ec = EC(f"Tyre model at lap {lap}", x_title="tyre life (laps)", y_title="lap-time delta (s), fuel removed",
            x_min=1)
    for c, g in cur.groupby("Compound"):
        ec.line(c.title(), g["TyreLife"], g["Delta"], color=COLOR[c], width=2.5)
    return ec


def stint_bounds(stints) -> list[tuple[str, int, int]]:
    out, s = [], 1
    for c, n in stints:
        out.append((c, s, s + n - 1))
        s += n
    return out


# --------------------------------------------------------------------------- pages

def page_planner():
    data = load_all()
    laps, pits, model, events, sc = data
    circuits = sorted(laps["Circuit"].unique())
    last = laps.sort_values("RaceDate")["Circuit"].iloc[-1]

    with st.sidebar:
        st.subheader("Race")
        season = st.selectbox("Season", [2026, 2025, 2024, 2023], index=0)
        circuit = st.selectbox("Circuit", circuits, index=circuits.index(last))
        hist = laps[laps["Circuit"] == circuit]
        total = st.number_input("Laps", 20, 90, int(hist["TotalLaps"].mode().iloc[0]))
        pit_default = pit_loss_lookup(pits, circuit, season)
        pit_loss = st.number_input("Pit loss (s)", 10.0, 40.0, round(pit_default, 1), 0.1, format="%.1f",
                                   help=f"median green-flag stop here: {pit_default:.1f}s")
        temp_default = float(hist["TrackTemp"].median()) if hist["TrackTemp"].notna().any() else 35.0
        track_temp = st.slider("Track temp (°C)", 15.0, 60.0, round(temp_default, 0), 1.0)
        max_stops = st.select_slider("Max stops", [1, 2, 3], 3)

        st.subheader("Tyre sets")
        sess = race_session(circuit, season)
        sources = ["Typical front-runner", "Typical midfield", "Unlimited new"]
        invs = weekend_inventories(sess["session_key"], sess) if sess else {}
        if invs:
            sources.insert(0, "Driver (from weekend)")
        src = st.radio("Source", sources, label_visibility="collapsed")
        if src == "Driver (from weekend)":
            names = weekend_drivers(sess["session_key"])
            drv = st.selectbox("Driver", sorted(invs), format_func=lambda n: names.get(n, str(n)))
            inv0 = Inventory(invs[drv])
        elif src == "Typical front-runner":
            inv0 = Inventory.typical(True)
        elif src == "Typical midfield":
            inv0 = Inventory.typical(False)
        else:
            inv0 = None
        inv = None
        if inv0 is not None:
            edited = st.data_editor(
                inv0.to_frame(), num_rows="dynamic", hide_index=True, key=f"inv_{src}_{circuit}_{season}",
                column_config={"Compound": st.column_config.SelectboxColumn(options=list(COLOR)[:3], required=True),
                               "Age": st.column_config.NumberColumn("Laps used", min_value=0, max_value=40)})
            inv = Inventory.from_frame(edited)
            st.caption("Age = laps already on the set (0 = new). Edit freely.")

        st.subheader("Risk & calibration")
        use_sc = st.toggle("Safety car / VSC / red flag risk", True)
        sc_scale = st.slider("Risk multiplier", 0.0, 3.0, 1.0, 0.1, disabled=not use_sc)
        use_fp = st.toggle("Calibrate on this weekend's practice", False, disabled=sess is None or openf1.OFFLINE,
                           help="needs live OpenF1 access: run the app locally" if openf1.OFFLINE else None)

    correction, fp_laps = (None, 0)
    if use_fp and sess:
        correction, fp_laps = practice_correction(sess["session_key"], sess, int(total))
    inv_key = None if inv is None else tuple((c, tuple(inv.ages(c))) for c in ("SOFT", "MEDIUM", "HARD"))
    if inv is not None and len(inv.compounds()) < 2:
        st.error("Need sets of at least two dry compounds.")
        return
    opt, ranked, scen = run_optimiser(circuit, season, int(total), float(pit_loss), float(track_temp), inv_key,
                                      int(max_stops), use_sc, float(sc_scale),
                                      (sess or {}).get("session_key") if correction is not None else None, correction)
    if ranked.empty:
        st.error("No feasible strategy with these tyre sets.")
        return
    seqs = by_sequence(ranked) if use_sc else ranked.drop_duplicates("label").reset_index(drop=True)

    st.markdown(f"### {circuit} {season}")
    if openf1.OFFLINE:
        st.caption("Static build running in your browser: data frozen at build time, practice calibration off. "
                   "Run locally (`streamlit run app.py`) for live OpenF1 data.")
    s = sc.summary(circuit, int(total))
    c = st.columns(7)
    cn = [model.compounds.get(f"{season}|{circuit}|{x}") for x in ("HARD", "MEDIUM", "SOFT")]
    c[6].metric("Compounds H/M/S", "/".join(cn) if all(cn) else "unknown",
                help="Pirelli nomination for this race (data/compounds.csv). Unknown → the model uses "
                     "circuit history without the compound-number terms.")
    c[0].metric("Laps", int(total))
    c[1].metric("Pit loss", f"{pit_loss:.1f}s")
    c[2].metric("P(neutralisation)", f"{min(1, s['p_any'] * sc_scale):.0%}" if use_sc else "off",
                help=f"SC {s['p_SC']:.0%} · VSC {s['p_VSC']:.0%} · red {s['p_RED']:.0%} at ×1, "
                     f"from {s['races_observed']} races here (shrunk to the all-circuit average)")
    c[3].metric("Stop under SC / VSC", f"{sc.pit_factor['SC']:.0%} / {sc.pit_factor['VSC']:.0%}",
                help="cost of a stop under neutralisation, as a fraction of a green-flag stop (measured)")
    c[4].metric("Tyre-life caps S/M/H", "/".join(str(opt.limits.get(x, "-")) for x in ("SOFT", "MEDIUM", "HARD")),
                help="max laps on a set: what the data shows at this circuit/season (+5%)")
    c[5].metric("Practice laps used", fp_laps if correction is not None else "–")

    # ---- ranked table, with filters; selecting rows sets the comparison
    seqs = seqs.copy()
    seqs["start"] = seqs["stints"].map(lambda x: x[0][0])
    seqs["uses"] = seqs["stints"].map(lambda x: {st_[0] for st_ in x})
    left, right = st.columns([5, 4])
    with left:
        st.markdown("**Ranked strategies**")
        f = st.columns([2, 3, 3, 2])
        stop_opts = sorted(seqs["stops"].unique())
        keep("f_stops", stop_opts, multi=True)
        f_stops = f[0].multiselect("Stops", stop_opts, key="f_stops", placeholder="any")
        cmp_opts = [x for x in ("SOFT", "MEDIUM", "HARD") if x in set().union(*seqs["uses"])]
        f_start = f[1].multiselect("Start on", cmp_opts, key="f_start", placeholder="any",
                                   format_func=lambda x: x.title())
        f_uses = f[2].multiselect("Must use", cmp_opts, key="f_uses", placeholder="any",
                                  format_func=lambda x: x.title())
        top_n = f[3].number_input("Rows", 3, 60, 15, key="f_rows")
        flt = seqs
        if f_stops:
            flt = flt[flt["stops"].isin(f_stops)]
        if f_start:
            flt = flt[flt["start"].isin(f_start)]
        if f_uses:
            flt = flt[flt["uses"].map(lambda u: set(f_uses) <= u)]
        top_rows = flt.head(int(top_n)).copy()
        top_rows["pit laps"] = top_rows["pit_laps"].map(lambda x: ", ".join(map(str, x)))
        cols = {"label": "strategy", "stops": "stops", "pit laps": "pit laps"}
        if use_sc:
            cols.update({"window": "1st stop window", "gap": "expected Δ (s)", "green_gap": "green Δ (s)",
                         "p_best": "P(best)"})
        else:
            cols.update({"gap": "Δ (s)"})
        tbl = top_rows[list(cols)].rename(columns=cols)
        cfg = {"P(best)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)}
        for k in ("expected Δ (s)", "green Δ (s)", "Δ (s)"):
            cfg[k] = st.column_config.NumberColumn(format="+%.1f")
        if tbl.empty:
            st.info("No strategy matches these filters.")
        sel = st.dataframe(tbl, hide_index=True, column_config=cfg, height=min(36 * len(tbl) + 38, 560),
                           on_select="rerun", selection_mode="multi-row", key="rank_tbl")
        picked_rows = [tbl.iloc[i]["strategy"] for i in sel.selection.rows if i < len(tbl)]
        note('Tick rows to compare them. (n) = set already has n laps. Expected Δ averages over neutralisation '
             'scenarios with the team re-planning when one happens; green Δ assumes no interruption; '
             'P(best) = probability this plan ends up the fastest. The window lists first-stop laps '
             'within 1 s of the best.')
    with right:
        labels = list(seqs["label"])
        if picked_rows and picked_rows != st.session_state.get("_last_rows"):
            st.session_state["compare"] = picked_rows[:8]
        st.session_state["_last_rows"] = picked_rows
        keep("compare", labels, multi=True)
        if not st.session_state.get("compare"):
            st.session_state["compare"] = list(flt["label"].head(3)) or labels[:3]
        a, b = st.columns([3, 1])
        pick = a.multiselect("Compare", labels, key="compare", max_selections=8)
        keep("hl", ["none"] + pick)
        hl = b.selectbox("Highlight", ["none"] + pick, key="hl", help="emphasise one strategy in every chart")
        hl = None if hl == "none" else hl
        chosen = seqs[seqs["label"].isin(pick)].set_index("label").loc[pick] if pick else seqs.head(0)
        rows = [(lab, r["stints"], r["ages"]) for lab, r in chosen.iterrows()]
        if rows:
            show(stint_chart(rows, int(total), highlight=hl), key="g1")
        if use_sc and len(chosen) and len(scen):
            kinds = [k for k in KINDS if any(s_["kind"] == k for s_ in scen)]
            kind = st.segmented_control("Neutralisation", kinds, default=kinds[0], key="sc1_kind",
                                        label_visibility="collapsed") or kinds[0]
            show(scenario_fig(chosen, scen, int(total), kind), key="sc1", highlight=hl)

    if not len(chosen):
        return
    a, b = st.columns(2)
    with a:
        with options():
            fuel = st.toggle("Include fuel effect", True, key="tr_fuel")
        show(trace_fig(opt, chosen, fuel), key="tr", highlight=hl)
    with b:
        with options():
            keep("gap_ref", list(chosen.index))
            ref = st.selectbox("Reference (zero line)", list(chosen.index), key="gap_ref")
        show(gap_fig(opt, chosen, ref), key="gap", highlight=hl)
    a, b = st.columns(2)
    with a:
        show(window_fig(opt, chosen), key="win", highlight=hl)
    with b:
        slot = st.container()
        with options():
            lap = st.slider("At race lap", 1, int(total), int(total) // 2, key=f"deg_lap_{total}",
                            help="fuel is removed, but the tyre model has a race-progress term")
        with slot:
            show(deg_fig(opt, lap), key="deg")
    if use_sc:
        with options():
            cum = st.toggle("Cumulative", False, key="hz_cum")
        show(hazard_fig(sc, circuit, int(total), sc_scale, cum), key="hz")

    planner_sim(circuit, int(season), int(total), float(track_temp), float(pit_loss), seqs, flt, pick, use_sc,
                float(sc_scale), names.get(drv, "").split(" · ")[0] if src == "Driver (from weekend)" else None)


def planner_sim(circuit, season, total, track_temp, pit_loss, seqs, flt, pick, use_sc, sc_scale, my_driver):
    st.markdown("#### Race simulation with track position")
    note("The ranking above is time-only: it assumes clean air. Here the whole field is simulated lap by lap: "
         "cars get stuck behind slower cars unless an overtake succeeds (probability fitted from 15k real "
         "overtaking chances: pace advantage, gap, circuit), and safety cars bunch the field. Strategies are "
         "then ranked by where they finish.")
    if not st.toggle("Run the race simulation", False, key="sim_on"):
        return
    om = load_overtake()
    src_txt, fp, src_sk, is_this_race = field_paces(circuit, season)
    drivers = list(fp["Driver"])
    c = st.columns([2, 2, 3, 2])
    keep("sim_me", drivers)
    default_me = my_driver if my_driver in drivers else drivers[min(3, len(drivers) - 1)]
    if "sim_me" not in st.session_state:
        st.session_state["sim_me"] = default_me
    me = c[0].selectbox("Your car", drivers, key="sim_me",
                        format_func=lambda d: f"{d} · {fp.set_index('Driver').loc[d, 'Team']}")
    pace_rank = drivers.index(me) + 1
    start = c[1].number_input("Start position", 1, len(drivers), pace_rank, key=f"sim_start_{me}")
    modes = ["Model mix", "All on the model's best"] + (["What they actually ran"] if is_this_race else [])
    keep("sim_field", modes)
    mode = c[2].radio("Rest of the field", modes, horizontal=True, key="sim_field",
                      help="Model mix: each car gets one of the model's top strategies (weighted by how close "
                           "to the best it is)")
    runs = c[3].select_slider("Runs", [50, 100, 150, 250, 400], 150, key="sim_runs")
    note(f"Pace {src_txt}, clean-air laps, relative to the fastest car. Grid: your car at P{start}, "
         f"the rest in pace order.")

    # field
    gaps = om.start_gaps(len(drivers))
    others = [d for d in drivers if d != me]
    order = others[:start - 1] + [me] + others[start - 1:]
    top = seqs.head(6)
    w = np.exp(-top["gap"].clip(lower=0).to_numpy() / 3.0)
    rng = np.random.default_rng(11)
    actual = {}
    if mode == "What they actually ran":
        laps = load_all()[0]
        acts = actual_strategies(laps[laps["SessionKey"] == src_sk])
        from f1strat.racesim import stints_from_lengths
        actual = {a["Driver"]: (stints_from_lengths(a["stints"], total), list(a["ages"])) for _, a in acts.iterrows()
                  if all(c_ in ("SOFT", "MEDIUM", "HARD") for c_, _ in a["stints"])}
    field_key = []
    for k, d in enumerate(order):
        row = fp.set_index("Driver").loc[d]
        if d in actual:
            st_, ag = actual[d]
        else:
            j = 0 if mode != "Model mix" else int(rng.choice(len(top), p=w / w.sum()))
            st_, ag = top.iloc[j]["stints"], top.iloc[j]["ages"]
        field_key.append((d, float(row["pace"]), tuple(tuple(x) for x in st_), tuple(int(a) for a in ag),
                          float(gaps[k]), str(row["Team"])))
    me_idx = order.index(me)
    cands = list(dict.fromkeys(list(pick) + list(flt["label"].head(6))))[:8]
    cs = seqs.set_index("label")
    cand_key = tuple((lab, tuple(tuple(x) for x in cs.loc[lab, "stints"]), tuple(int(a) for a in cs.loc[lab, "ages"]))
                     for lab in cands if lab in cs.index)
    if not cand_key:
        st.info("No strategies to simulate.")
        return
    df, detail = run_field_sim(circuit, season, total, track_temp, pit_loss, me_idx, tuple(field_key), cand_key,
                               int(runs), use_sc, sc_scale)
    timeexp = cs["gap"]
    sim_tbl = df.assign(**{"time-only Δ (s)": df["strategy"].map(timeexp),
                        "P10–P90": [f"P{a:.0f}–P{b:.0f}" for a, b in zip(df["p10"], df["p90"])]})
    sim_tbl = sim_tbl[["strategy", "mean_pos", "median_pos", "P10–P90", "p_win", "p_podium", "p_points", "time",
                 "time-only Δ (s)"]].rename(columns={"mean_pos": "mean pos", "median_pos": "median",
                                                    "p_win": "P(win)", "p_podium": "P(podium)",
                                                    "p_points": "P(points)", "time": "race time Δ (s)"})
    a, b = st.columns([5, 4])
    with a:
        st.markdown(f"**{me} from P{start}: strategies ranked by finishing position**")
        pc = {k: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
              for k in ("P(win)", "P(podium)", "P(points)")}
        st.dataframe(sim_tbl, hide_index=True, column_config={
            **pc, "mean pos": st.column_config.NumberColumn(format="%.2f"),
            "race time Δ (s)": st.column_config.NumberColumn(format="+%.1f"),
            "time-only Δ (s)": st.column_config.NumberColumn(format="+%.1f")})
        note(f"~{np.mean([v['passes'] for v in detail.values()]):.0f} on-track passes per simulated race. "
             "Race time Δ includes time lost in traffic; time-only Δ is the clean-air ranking above.")
    keep("sim_hl", list(df["strategy"]))
    box, lines = sim_figs(df, detail, total, int(start), st.session_state.get("sim_hl"))
    with b:
        show(box, key="simbox")
    st.selectbox("Band for", list(df["strategy"]), key="sim_hl", help="which plan's 10–90% band to shade")
    show(lines, key="simlap")


def page_replay():
    laps, pits, model, events, sc = load_all()
    races = laps.groupby("SessionKey").agg(Season=("Season", "first"), Circuit=("Circuit", "first"),
                                           Date=("RaceDate", "first")).sort_values("Date", ascending=False)
    with st.sidebar:
        st.subheader("Race")
        seasons = sorted(races["Season"].unique(), reverse=True)
        season_f = st.selectbox("Season", seasons, key="rp_season")
        sub = races[races["Season"] == season_f]
        keep("rp_race", list(sub.index))
        sk = st.selectbox("Race", list(sub.index), key="rp_race",
                          format_func=lambda k: f"{races.loc[k, 'Circuit']}  ({races.loc[k, 'Date']:%d %b})")
    race = laps[laps["SessionKey"] == sk]
    circuit, season = races.loc[sk, "Circuit"], int(races.loc[sk, "Season"])
    total = int(race["TotalLaps"].iloc[0])
    st.markdown(f"### {season} {circuit} — race replay")
    ev = events[events["SessionKey"] == sk]
    ev_list = [(int(e.start), int(e.end), e.kind) for e in ev.itertuples(index=False)]

    try:
        result = race_result(int(sk))
    except Exception:
        result = {}
    acts = actual_strategies(race)
    acts["pos"] = acts["DriverNumber"].map(result)
    acts["Team"] = acts["Driver"].map(race.groupby("Driver")["Team"].first())
    acts = acts.sort_values("pos", na_position="last").reset_index(drop=True)
    acts["row"] = [f"P{int(p)} {d}" if pd.notna(p) else d for p, d in zip(acts["pos"], acts["Driver"])]

    c = st.columns(4)
    c[0].metric("Laps", total)
    c[1].metric("Neutralisations", ", ".join(f"{k} L{a}-{b}" for a, b, k in ev_list) or "none")
    c[2].metric("Winner", f"{acts.iloc[0]['Driver']}  {acts.iloc[0]['strategy']}" if len(acts) else "–")
    c[3].metric("Most common", acts["strategy"].value_counts().index[0] if len(acts) else "–")

    # ---- strategies of the field, filterable
    with options():
        teams = sorted(acts["Team"].dropna().unique())
        f_team = st.multiselect("Teams", teams, key=f"rg_team_{sk}", placeholder="all")
        strats = list(acts["strategy"].value_counts().index)
        f_strat = st.multiselect("Strategies", strats, key=f"rg_strat_{sk}", placeholder="all")
        n_cls = int(acts["pos"].max()) if acts["pos"].notna().any() else len(acts)
        f_pos = st.slider("Finishing positions", 1, max(2, n_cls), (1, max(2, n_cls)), key=f"rg_pos_{sk}")
        order = st.radio("Order by", ["Result", "Strategy", "Team", "First stop"], horizontal=True, key="rg_order")
    view = acts.copy()
    if f_team:
        view = view[view["Team"].isin(f_team)]
    if f_strat:
        view = view[view["strategy"].isin(f_strat)]
    view = view[view["pos"].isna() | view["pos"].between(*f_pos)]
    if order == "Strategy":
        view = view.sort_values(["strategy", "pos"])
    elif order == "Team":
        view = view.sort_values(["Team", "pos"])
    elif order == "First stop":
        view = view.assign(fs=view["pit_laps"].map(lambda x: x[0] if len(x) else 999)).sort_values(["fs", "pos"])
    rows = [(r["row"], stint_bounds(r["stints"]), r["ages"]) for _, r in view.iterrows()]
    if rows:
        show(stint_chart(rows, total, ev_list), key="rg")
    else:
        st.info("No drivers match these filters.")
    note('Hatched = started the stint on a used set; label shows its age. Shaded = SC / VSC / red flag.')

    a, b = st.columns([3, 2])
    with a:
        drivers = list(acts["Driver"])
        teams_all = sorted(acts["Team"].dropna().unique())
        q = st.columns([3, 2])
        keep("lt_drivers", drivers, multi=True)
        if not st.session_state.get("lt_drivers"):
            st.session_state["lt_drivers"] = drivers[:3]
        team_of = dict(zip(acts["Driver"], acts["Team"]))

        def _add_team():
            t = st.session_state["lt_team"]
            if t != "–":
                extra = [d for d in drivers if team_of.get(d) == t]
                st.session_state["lt_drivers"] = list(dict.fromkeys(st.session_state["lt_drivers"] + extra))
                st.session_state["lt_team"] = "–"

        q[1].selectbox("Add a team", ["–"] + teams_all, key="lt_team", on_change=_add_team)
        sel = q[0].multiselect("Drivers", drivers, key="lt_drivers")
        with options():
            ymode = st.radio("Show", ["Lap time", "vs field median", "vs a driver"], horizontal=True, key="lt_mode",
                             help="fuel-corrected; 'vs field median' removes track evolution and traffic waves")
            ref_d = None
            if ymode == "vs a driver":
                keep("lt_ref", drivers)
                ref_d = st.selectbox("Reference driver", drivers, key="lt_ref")
            clean_only = st.toggle("Clean laps only", False, key="lt_clean",
                                   help="drops pit in/out laps, neutralised laps and outliers")
            smooth = st.slider("Rolling median (laps)", 1, 9, 1, 2, key="lt_smooth")
        field = race[race["IsClean"]].groupby("LapNumber")["LapTimeFC"].median()
        refser = race[race["Driver"] == ref_d].set_index("LapNumber")["LapTimeFC"] if ref_d else None
        if ymode == "Lap time":
            clean = race[race["IsClean"]]["LapTimeFC"]
            lo, hi = (clean.quantile(0.01) - 0.5, clean.quantile(0.99) + 1.5) if len(clean) else (None, None)
            ytitle = "fuel-corrected lap time (s)"
        else:
            lo, hi = -3.0, 4.0
            ytitle = "s slower than " + ("field median" if ymode == "vs field median" else ref_d)
        ec = EC("Lap times (dots = clean laps, coloured by compound)", height=400, x_title="lap", y_title=ytitle,
                x_min=1, x_max=total, y_min=round(lo, 1) if lo is not None else None,
                y_max=round(hi, 1) if hi is not None else None, zoom="xy")
        for j, d in enumerate(sel):
            g = race[(race["Driver"] == d)].sort_values("LapNumber").set_index("LapNumber")
            if clean_only:
                g = g[g["IsClean"]]
            y = g["LapTimeFC"]
            if smooth > 1:
                y = y.rolling(smooth, center=True, min_periods=1).median()
            if ymode == "vs field median":
                y = y - field.reindex(y.index)
            elif refser is not None:
                y = y - refser.reindex(y.index)
            col = LINE[j % len(LINE)]
            ec.line(d, y.index, y, color=col, width=1.4)
            cl = g["IsClean"].to_numpy()
            ec.scatter(d, y.index[cl], y[cl], colors=list(g["Compound"][cl].map(COLOR).fillna("#888")), size=6,
                       border=col, opacity=1,
                       labels=[f"lap {k} · {c_.title()} · life {int(t)}" for k, c_, t in
                               zip(y.index[cl], g["Compound"][cl], g["TyreLife"][cl].fillna(0))])
        for k0, k1, kind in ev_list:
            ec.vband(k0 - 0.5, k1 + 0.5, kind, EVENT_COLOR[kind])
        show(ec, key="lt")
    with b:
        sess = race_session(circuit, season)
        invs = weekend_inventories(int(sk), sess) if sess else {}
        if invs:
            num = dict(zip(acts["DriverNumber"], acts["Driver"]))
            tab = pd.DataFrame([{"driver": num.get(n, n),
                                 **{c[0]: " ".join(str(a) for a in v.get(c, [])) for c in ("SOFT", "MEDIUM", "HARD")}}
                                for n, v in invs.items() if n in num])
            order_ = {d: i for i, d in enumerate(acts["Driver"])}
            tab = tab.sort_values("driver", key=lambda s: s.map(order_))
            st.markdown("**Race-start tyre sets** (laps on each set, 0 = new; reconstructed)")
            st.dataframe(tab, hide_index=True, height=360)

    st.markdown("#### What would the model have done?")
    if not invs or not len(acts):
        st.info("No weekend tyre data for this race.")
        return
    who = st.selectbox("For driver", list(acts["Driver"]), index=0, key=f"rp_who_{sk}")
    dn = int(acts.set_index("Driver").loc[who, "DriverNumber"])
    inv_sets = invs.get(dn, Inventory.typical(True).sets)
    pre, best = replay_picks(int(sk), who, tuple((c, tuple(v)) for c, v in sorted(inv_sets.items())))
    actual = acts.set_index("Driver").loc[who]
    rows = [(f"{who} actual", stint_bounds(actual["stints"]), actual["ages"]),
            ("model pick (pre-race)", pre.stints, pre.ages),
            ("best with hindsight", best.stints, best.ages)]
    show(stint_chart(rows, total, ev_list), key="cmp")
    note('In-sample: the saved model was trained on all races including this one. '
         'For honest out-of-sample numbers see Evaluation. "Best with hindsight" knows when the '
         'neutralisations happened and how the tyres actually behaved in this race.')
    if st.toggle("Simulate where each would have finished (track position)", False, key="rp_sim"):
        out = replay_sim(int(sk), who, tuple((c, tuple(v)) for c, v in sorted(inv_sets.items())))
        if out is None:
            st.info("Not enough of the field ran dry tyres the whole race to simulate it.")
            return
        df, detail = out
        real = acts.set_index("Driver").loc[who, "pos"]
        tbl = df[["strategy", "label", "mean_pos", "p10", "p90", "time"]].rename(columns={
            "label": "plan", "mean_pos": "mean pos", "p10": "P10", "p90": "P90", "time": "race time Δ (s)"})
        st.dataframe(tbl, hide_index=True, column_config={
            "mean pos": st.column_config.NumberColumn(format="%.2f"),
            "race time Δ (s)": st.column_config.NumberColumn(format="+%.1f")})
        note(f"Real result: P{int(real) if pd.notna(real) else '?'}. The rest of the field runs what it really ran, "
             "with its pace on the day and the real safety cars; only this driver's strategy changes.")
        box, lines = sim_figs(df, detail, total)
        a, b = st.columns(2)
        with a:
            show(box, key="rp_box")
        with b:
            show(lines, key="rp_lines")


def page_eval():
    res = {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in eval_results().items()}
    st.markdown("### Held-out evaluation")
    if not res:
        st.info("No saved evaluation yet. Run `python -m f1strat evaluate`.")
        return
    note('Trained on all races before the test window; tested on the most recent '
         'races, never seen in training. Recompute with <code>python -m f1strat evaluate</code>.')
    rs = res.get("regret_summary")
    if rs is not None:
        st.markdown("**Time lost vs the best strategy with hindsight** (realised safety cars, the race's own tyre "
                    "behaviour, winner's tyre sets, re-planning at the first neutralisation)")
        st.dataframe(rs.rename(columns={"within_5s": "races ≤5s"}), column_config={
            c: st.column_config.NumberColumn(format="%.1f") for c in ("mean", "median", "max")})
    a, b = st.columns(2)
    with a:
        cc = res.get("cost_check_summary")
        if cc is not None:
            st.markdown("**Does the tyre model explain real drivers' race times?** "
                        "(green-lap time minus qualifying pace, demeaned per race)")
            st.dataframe(cc, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                            for c in ("median_race_corr", "var_explained", "teammate_sign_acc")})
    with b:
        ag = res.get("agreement_summary")
        if ag is not None:
            st.markdown("**Agreement with what the winner / top 5 ran**")
            st.dataframe(ag)
        if res.get("inventory_rate") is not None:
            st.metric("Race stints explained by reconstructed tyre sets", f"{res['inventory_rate']:.0%}")
    rg = res.get("regrets")
    if rg is not None:
        rcols = [c for c in rg.columns if c.endswith("|regret")]
        choosers = [c.split("|")[0] for c in rcols]
        with options():
            view = st.radio("View", ["Per race", "Distribution"], horizontal=True, key="ev_view")
            races_all = list(rg["Circuit"])
            f_races = st.multiselect("Races", races_all, key="ev_races", placeholder="all")
            keep("ev_sort", ["test order"] + choosers)
            sort_by = st.selectbox("Sort races by", ["test order"] + choosers, key="ev_sort")
            cap = st.slider("Cap bars at (s)", 5, 120, 60, 5, key="ev_cap")
        d = rg if not f_races else rg[rg["Circuit"].isin(f_races)]
        if sort_by != "test order":
            d = d.sort_values(f"{sort_by}|regret", key=lambda s: pd.to_numeric(s, errors="coerce"), ascending=False)
        if view == "Per race":
            ec = EC("Regret per race", height=400, x_cats=list(d["Circuit"]), y_title="s lost", tooltip="axis",
                    y_min=0, y_max=cap)
            ec.x["axisLabel"]["rotate"] = 30
            for j, (c, name) in enumerate(zip(rcols, choosers)):
                ec.bar(name, d["Circuit"], pd.to_numeric(d[c], errors="coerce").clip(upper=cap),
                       color=LINE[j % len(LINE)])
        else:
            ec = EC("Regret distribution", height=400, y_title="s lost", zoom=None)
            ec.box("regret", {name: pd.to_numeric(d[c], errors="coerce").to_numpy() for c, name in zip(rcols, choosers)},
                   labels={name: list(d["Circuit"]) for name in choosers})
        show(ec, key="rg_eval")
        st.dataframe(d, hide_index=True)
    ss = res.get("sim_summary")
    if ss is not None:
        st.markdown("**Positions in a simulated race** (track position): the real field, real safety cars, "
                    "pace on the day; one top-5 driver's strategy swapped for each chooser's pick. "
                    "Change in finishing position vs what they really ran; negative = gains places.")
        sck = res.get("sim_check")
        if sck is not None and len(sck):
            c = st.columns(3)
            c[0].metric("Sim vs real result (Spearman)", f"{pd.to_numeric(sck['spearman']).median():.2f}",
                        help="everyone on their real strategy: does the simulation reproduce the real order?")
            c[1].metric("Mean |position error|", f"{pd.to_numeric(sck['mae']).mean():.2f}")
            c[2].metric("Simulated passes / race", f"{pd.to_numeric(sck['passes']).mean():.0f}")
        st.dataframe(ss.rename(columns={"mean_d_pos": "mean Δpos", "median_d_pos": "median Δpos",
                                        "gains_half_place": "gains ≥½ place", "loses_half_place": "loses ≥½ place",
                                        "mean_d_time": "mean Δtime (s)"}),
                     column_config={k: st.column_config.NumberColumn(format="%.2f")
                                    for k in ("mean Δpos", "median Δpos", "mean Δtime (s)")} |
                                   {k: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                                    for k in ("gains ≥½ place", "loses ≥½ place")})
        sim = res.get("sim")
        if sim is not None and len(sim):
            sim = sim[sim["chooser"] != "actual"]
            with options():
                f_c = st.multiselect("Races", sorted(sim["Circuit"].unique()), key="ev_sim_c", placeholder="all")
            if f_c:
                sim = sim[sim["Circuit"].isin(f_c)]
            groups = {n: pd.to_numeric(g["d_pos"]).to_numpy() for n, g in sim.groupby("chooser", sort=False)}
            labels = {n: list(g["Driver"] + " " + g["Circuit"] + ": " + g["plan"]) for n, g in
                      sim.groupby("chooser", sort=False)}
            ec = EC("Position change per driver-race (negative = gains places)", height=380,
                    y_title="Δ finishing position vs real strategy", zoom=None)
            ec.box("Δpos", groups, labels=labels)
            ec.hline(0)
            show(ec, key="ev_sim")
    ccd = res.get("cost_check")
    if ccd is not None and "m_hier" in ccd:
        d = ccd.copy()
        model_cols = [c for c in ("m_hier", "m_hier+fp", "m_oracle", "m_stops") if c in d]
        with options():
            xcol = st.selectbox("Predictor", model_cols, key="ccs_x",
                                help="m_hier = tyre model; m_oracle = with the race's own correction; "
                                     "m_stops = stops × pit loss only")
            circ = sorted(d["Circuit"].unique())
            f_c = st.multiselect("Races", circ, key="ccs_c", placeholder="all")
            by_race = st.toggle("Colour by race", True, key="ccs_col")
        if f_c:
            d = d[d["Circuit"].isin(f_c)]
        for col in (xcol, "r"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
            d[col] = d[col] - d[col].groupby(d["Circuit"]).transform("mean")
        groups = d.groupby("Circuit") if by_race else [("drivers", d)]
        ec = EC("Per driver: predicted vs actual", height=460, x_title="predicted strategy cost (s, vs race mean)",
                y_title="actual pace-adjusted time (s, vs race mean)", zoom="xy", tooltip="item")
        for j, (name, g) in enumerate(groups):
            ec.scatter(name, g[xcol], g["r"], color=LINE[j % len(LINE)], labels=list(g["Driver"] + " " + g["Circuit"]))
        vals = d[[xcol, "r"]].to_numpy(dtype=float)
        lim = float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0
        diag = ec.line("y = x", [-lim, lim], [-lim, lim], color="#6B7280", width=1, dash="dashed")
        diag["silent"] = True
        show(ec, key="ccs")


def page_model():
    laps, pits, model, events, sc = load_all()
    circuits = sorted(laps["Circuit"].unique())
    with st.sidebar:
        circuit = st.selectbox("Circuit", circuits, index=circuits.index("Silverstone") if "Silverstone" in circuits else 0)
        lap_frac = st.slider("Race progress", 0.1, 0.9, 0.5, 0.1)
    total = int(laps.loc[laps["Circuit"] == circuit, "TotalLaps"].mode().iloc[0])
    seasons_here = sorted(laps.loc[laps["Circuit"] == circuit, "Season"].unique())
    st.markdown(f"### Tyre model — {circuit}")
    with options():
        f_seasons = st.multiselect("Seasons", [2023, 2024, 2025, 2026], default=[2023, 2024, 2025, 2026],
                                   key="mc_seasons")
        f_cmp = st.multiselect("Compounds", ["SOFT", "MEDIUM", "HARD"], default=["SOFT", "MEDIUM", "HARD"],
                               key="mc_cmp", format_func=lambda x: x.title())
        rel = st.toggle("Relative to medium", False, key="mc_rel", help="compound offset vs a medium of the same age")
        raw = st.toggle("Overlay the real laps", False, key="mc_raw",
                        help="clean laps here, as delta to each driver's median lap in that race, binned by tyre life")
    dash = {2023: "dotted", 2024: [8, 3, 2, 3], 2025: "dashed", 2026: "solid"}
    ec = EC("Compound pace and degradation by season", height=460, x_title="tyre life (laps), capped at observed life",
            y_title="vs medium of same age (s)" if rel else "lap-time delta (s), fuel removed", x_min=1, zoom="xy")
    for season in f_seasons:
        cur = season_curves(circuit, season, total, max(1, int(total * lap_frac))).copy()
        if rel:
            med = cur[cur["Compound"] == "MEDIUM"].set_index("TyreLife")["Delta"]
            cur["Delta"] = cur["Delta"] - cur["TyreLife"].map(med)
        for c, g in cur.groupby("Compound"):
            if c not in f_cmp:
                continue
            nm = f"{season} {c[0]}"
            ec.line(nm, g["TyreLife"], g["Delta"], color=COLOR[c], dash=dash[season])
        if raw and season in seasons_here and not rel:
            r = laps[(laps["Circuit"] == circuit) & (laps["Season"] == season) & laps["IsClean"]].copy()
            r["d"] = r["LapTimeFC"] - r.groupby("Driver")["LapTimeFC"].transform("median")
            r["bin"] = (r["TyreLife"] // 3) * 3 + 1.5
            for c, g in r[r["Compound"].isin(f_cmp)].groupby("Compound"):
                b_ = g.groupby("bin")["d"].agg(["median", "size"]).query("size >= 8")
                nm = f"{season} {c[0]}"
                ec.scatter(nm, b_.index, b_["median"], color=COLOR.get(c, "#888"), symbol="emptyCircle", size=9,
                           labels=[f"real laps, n={n}" for n in b_["size"]])
    show(ec, key="mc")
    if raw:
        note("Open circles: real clean laps, median per 3-lap tyre-life bin, relative to each driver's median "
             "lap in that race. Not fuel-free of strategy selection: only drivers who ran long stints reach the right side.")
    real = laps[(laps["Circuit"] == circuit) & laps["IsClean"]]
    a, b = st.columns(2)
    with a:
        st.markdown("**Clean laps in the data**")
        st.dataframe(real.groupby(["Season", "Compound"]).agg(laps=("LapTime", "size"),
                                                               max_life=("TyreLife", "max")).unstack("Compound"))
        with options():
            keep("pl_c", circuits, multi=True)
            others = st.multiselect("Compare circuits", circuits, key="pl_c", placeholder="just this one")
        sel_c = [circuit] + [x for x in others if x != circuit]
        pl = pits[pits["Circuit"].isin(sel_c)]
        if len(pl):
            groups = {f"{cc[:10]} {str(int(y))[2:]}": g["PitLoss"].to_numpy()
                      for cc in sel_c for y, g in pl[pl["Circuit"] == cc].groupby("Season")}
            ec = EC("Green-flag pit loss", height=320, y_title="s", zoom=None)
            ec.box("pit loss", groups, point_size=4)
            ec.x["axisLabel"]["rotate"] = 30 if len(groups) > 6 else 0
            show(ec, key="pl")
    with b:
        st.markdown("**Neutralisation risk by circuit** (per race, shrunk to the average)")
        rows = []
        for c in circuits:
            n = int(laps.loc[laps["Circuit"] == c, "TotalLaps"].mode().iloc[0])
            s = sc.summary(c, n)
            rows.append({"circuit": c, "races": s["races_observed"], "any": s["p_any"], "SC": s["p_SC"],
                         "VSC": s["p_VSC"], "red": s["p_RED"]})
        df = pd.DataFrame(rows).sort_values("any", ascending=False)
        st.dataframe(df, hide_index=True, height=420, column_config={
            k: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
            for k in ("any", "SC", "VSC", "red")})


def page_insights():
    laps, pits, model, events, sc = load_all()
    st.markdown("### Insights")
    t1, t2, t3 = st.tabs(["Team strategy scorecard", "Undercuts", "Overtaking"])

    with t1:
        card = load_table(str(config.SCORECARD_PATH))
        if card is None or card.empty:
            st.info("No scorecard yet. Run `python -m f1strat insights`.")
        else:
            seasons = sorted(card["Season"].unique(), reverse=True)
            c = st.columns([1, 3])
            season = c[0].selectbox("Season", seasons, key="sc_season")
            d = card[card["Season"] == season]
            note("Time each driver lost to strategy vs the best plan with hindsight for their own tyre sets "
                 "(real safety cars, the race's own tyre behaviour), <b>relative to the field median in that "
                 "race</b>. The yardstick ignores track position, so absolute numbers are inflated; the "
                 "comparison between teams is the useful part. Below zero = better calls than the field.")
            from f1strat.scorecard import team_table
            tt = team_table(card, int(season))
            with options():
                view = st.radio("View", ["Mean", "Distribution"], horizontal=True, key="sc_view")
                cap = st.slider("Clip at (s)", 10, 80, 40, 5, key="sc_cap")
            if view == "Mean":
                ec = EC(f"{season}: strategy time lost, relative to the field (per race)", height=380,
                        x_cats=list(tt.index), y_title="s vs field median", zoom=None, tooltip="item", y_scale=False)
                ec.bar("mean vs field", tt.index, tt["mean_vs_field"],
                       colors=["#81C784" if v < 0 else "#FF8A65" for v in tt["mean_vs_field"]],
                       tips=[f"{t}: {v:+.1f}s per race ({n} races)" for t, v, n in
                             zip(tt.index, tt["mean_vs_field"], tt["races"])], bar_width=36)
                ec.hline(0)
            else:
                ec = EC(f"{season}: strategy time lost vs field median, every driver-race", height=420,
                        y_title="s vs field median", zoom=None)
                ec.box("lost", {t: d.loc[d["Team"] == t, "lost_vs_field"].clip(-cap, cap).to_numpy() for t in tt.index},
                       labels={t: list(d.loc[d["Team"] == t, "Driver"] + " " + d.loc[d["Team"] == t, "Circuit"] + ": "
                                       + d.loc[d["Team"] == t, "strategy"]) for t in tt.index})
                ec.hline(0)
            ec.x["axisLabel"]["rotate"] = 25
            show(ec, key="sc_team")
            a, b = st.columns(2)
            with a:
                st.markdown("**Teams**")
                st.dataframe(tt.rename(columns={"mean_vs_field": "mean vs field (s)", "median_vs_field": "median vs field (s)",
                                                "best_call_share": "within 2 s of best", "mean_lost": "mean lost (s)"}),
                             column_config={"within 2 s of best": st.column_config.ProgressColumn(
                                 format="percent", min_value=0, max_value=1)} |
                             {k: st.column_config.NumberColumn(format="%+.1f") for k in
                              ("mean vs field (s)", "median vs field (s)", "mean lost (s)")})
            with b:
                st.markdown("**Drivers**")
                dd = d.groupby("Driver").agg(team=("Team", "first"), races=("lost", "size"),
                                             mean_vs_field=("lost_vs_field", "mean")).sort_values("mean_vs_field")
                st.dataframe(dd, column_config={"mean_vs_field": st.column_config.NumberColumn("mean vs field (s)",
                                                                                               format="%+.1f")})
            st.markdown("**Biggest strategy losses**")
            teams = sorted(d["Team"].unique())
            f_t = st.multiselect("Teams", teams, key="sc_teams", placeholder="all")
            w = d if not f_t else d[d["Team"].isin(f_t)]
            st.dataframe(w.sort_values("lost_vs_field", ascending=False)[
                ["Circuit", "Driver", "Team", "pos", "strategy", "pit_laps", "best", "best_pit_laps", "lost",
                 "lost_vs_field"]].head(40), hide_index=True,
                column_config={k: st.column_config.NumberColumn(format="%+.1f") for k in ("lost", "lost_vs_field")})

    with t2:
        uc = load_table(str(config.UNDERCUTS_PATH))
        if uc is None or uc.empty:
            st.info("No undercut table yet. Run `python -m f1strat insights`.")
        else:
            note("A car pits while within 3.5 s of the car ahead, which pits 1–6 laps later. Gain = gap before − "
                 "gap after both have stopped (positive = the undercut gained time); success = it ended up ahead. "
                 "Green-flag stops only.")
            c = st.columns([2, 2, 3])
            seasons = sorted(uc["Season"].unique())
            f_s = c[0].multiselect("Seasons", seasons, default=seasons, key="uc_seasons")
            circ = sorted(uc["Circuit"].unique())
            f_c = c[1].multiselect("Circuits", circ, key="uc_circ", placeholder="all")
            min_n = c[2].slider("Min attempts per circuit", 1, 10, 3, key="uc_min")
            u = uc[uc["Season"].isin(f_s)]
            if f_c:
                u = u[u["Circuit"].isin(f_c)]
            c = st.columns(4)
            c[0].metric("Attempts", len(u))
            c[1].metric("Median gain", f"{u['gain'].median():+.1f}s" if len(u) else "–")
            c[2].metric("Success rate", f"{u['success'].mean():.0%}" if len(u) else "–")
            c[3].metric("Median gap before", f"{u['gap_before'].median():.1f}s" if len(u) else "–")
            a, b = st.columns(2)
            with a:
                g = u.groupby("laps_later")
                ec = EC("The longer the target stays out, the more the undercut gains", height=360,
                        x_cats=[str(k) for k in g.size().index], x_title="laps the target stayed out",
                        y_title="median gain (s)", y2_title="success rate %", zoom=None, y_scale=False)
                ec.bar("median gain (s)", g.size().index, g["gain"].median(), color="#4FC3F7", bar_width=34)
                ec.line("success rate %", [str(k) for k in g.size().index], g["success"].mean() * 100,
                        color="#FFD54F", symbol="circle", y_axis=1)
                ec.series[-1]["data"] = [p[1] for p in ec.series[-1]["data"]]
                show(ec, key="uc_laps")
            with b:
                ec = EC("Gap before vs gain (above the line = passed)", height=360,
                        x_title="gap to the car ahead before the stop (s)", y_title="gain (s)", zoom="xy", tooltip="item")
                for ok, col, nm in ((True, "#81C784", "worked"), (False, "#FF8A65", "failed")):
                    q_ = u[u["success"] == ok]
                    ec.scatter(nm, q_["gap_before"], q_["gain"], color=col,
                               labels=list(q_["Season"].astype(str) + " " + q_["Circuit"] + ": " + q_["undercutter"]
                                           + " on " + q_["target"] + " (+" + q_["laps_later"].astype(str) + " laps)"))
                diag = ec.line("gain = gap", [0, 3.5], [0, 3.5], color="#6B7280", width=1, dash="dashed")
                diag["silent"] = True
                show(ec, key="uc_scatter")
            st.markdown("**By circuit**")
            st.dataframe(undercut_summary(u, "Circuit", min_n), column_config={
                "success_rate": st.column_config.ProgressColumn("success rate", format="percent", min_value=0, max_value=1),
                **{k: st.column_config.NumberColumn(format="%+.2f") for k in ("median_gain", "mean_gain")},
                "median_gap_before": st.column_config.NumberColumn(format="%.2f")})
            with st.expander("All attempts"):
                st.dataframe(u.sort_values("gain", ascending=False), hide_index=True)

    with t3:
        om = load_overtake()
        seasons = sorted(int(x) for x in om.season)
        c = st.columns([1, 1, 1, 3])
        season = c[0].selectbox("Season", seasons[::-1], key="ov_season")
        adv = c[1].number_input("Pace advantage (s/lap)", 0.0, 3.0, 0.5, 0.1, key="ov_adv")
        gap = c[2].number_input("Gap (s)", 0.1, 1.0, 0.6, 0.1, key="ov_gap")
        note("Probability that a car starting a lap this close behind, with this pace advantage, is ahead by the end "
             "of the lap. Logistic fit on every green-lap opportunity (gap < 1 s): pace advantage from the lap model "
             f"(car pace + tyres), circuit and season terms shrunk to the average. Fitted: +1 s/lap pace multiplies "
             f"the odds by {np.exp(om.b_adv):.1f}; each 0.1 s of extra gap by {np.exp(om.b_gap * 0.1):.2f}.")
        tbl = om.table(season, adv, gap)
        a, b = st.columns([3, 2])
        with a:
            circs = list(tbl["Circuit"])
            with options():
                keep("ov_c", circs, multi=True)
                if "ov_c" not in st.session_state:
                    st.session_state["ov_c"] = [circs[0], circs[len(circs) // 2], circs[-1]]
                sel = st.multiselect("Circuits", circs, key="ov_c")
            x = np.linspace(-1, 3, 81)
            ec = EC(f"Overtaking probability at {gap:.1f} s gap", height=380,
                    x_title="pace advantage of the following car (s/lap)", y_title="P(pass this lap) %", y_min=0)
            for j, cc in enumerate(sel):
                ec.line(cc, x, om.p_pass(cc, season, x, gap) * 100, color=LINE[j % len(LINE)])
            ec.vline(adv, label=f"{adv:.1f} s/lap")
            show(ec, key="ov_curves")
        with b:
            st.dataframe(tbl.rename(columns={"raw pass rate": "raw rate (all chances)"}), hide_index=True,
                         height=380, column_config={
                             "P(pass)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                             "raw rate (all chances)": st.column_config.NumberColumn(format="%.2f")})


# --------------------------------------------------------------------------- main

if load_all() is None:
    st.error("No data/model yet. Run:  python -m f1strat fetch && python -m f1strat build && python -m f1strat train")
    st.stop()

nav = st.navigation([st.Page(page_planner, title="Planner", icon=":material/flag:", default=True),
                     st.Page(page_replay, title="Race replay", icon=":material/replay:"),
                     st.Page(page_eval, title="Evaluation", icon=":material/analytics:"),
                     st.Page(page_insights, title="Insights", icon=":material/insights:"),
                     st.Page(page_model, title="Model", icon=":material/tire_repair:")],
                    position="top")
nav.run()


def sidebar_footer():
    """Every page has a sidebar (this footer), so the top navigation sits in the same place
    on all pages: without one Streamlit spreads the nav across the full width."""
    laps = load_all()[0]
    last = laps.sort_values("RaceDate").iloc[-1]
    with st.sidebar:
        st.markdown(
            f'<div class="side-foot"><b>F1 STRATEGY</b><br>'
            f'{laps["SessionKey"].nunique()} races · {int(laps["Season"].min())}–{int(laps["Season"].max())}<br>'
            f'data to {int(last["Season"])} {last["Circuit"]} ({pd.Timestamp(last["RaceDate"]):%d %b})<br>'
            f'{"static build (in browser)" if openf1.OFFLINE else "live OpenF1"}</div>', unsafe_allow_html=True)


sidebar_footer()
