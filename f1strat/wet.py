"""Wet and mixed races: when do slicks and intermediates cross over, and what does a lap of
hesitation cost?

Works on ``history.WET_LAPS_PATH`` (2018– laps of every race with wet running) and
``history.DRY_REFS_PATH`` (dry-pace reference per circuit and season).

* ``race_summary``: per race and lap, the share of the field on wet tyres, the median lap
  time on each tyre type as a % above dry pace, rain, neutralisations;
* ``switches``: every slick↔wet change of each driver, with the time gained or lost
  relative to the field median across the transition;
* ``overlap_points``: laps where both tyre types are on track (≥ 2 cars each, green, no
  pit laps): the only laps where the crossover is directly observed;
* ``evaluate_rules``: leave-one-race-out tests of simple crossover rules.

    python -m f1strat.wet       # rule evaluation on all wet races
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .history import DRY_REFS_PATH, WET, WET_LAPS_PATH

MIN_GROUP = 2          # cars per tyre type for a lap to count as an overlap lap
TRANSITION_SPAN = 8    # switches within ±8 laps of the median form one transition


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    laps = pd.read_parquet(WET_LAPS_PATH)
    laps["SessionKey"] = laps["SessionKey"].astype(str)
    laps["wet"] = laps["Compound"].isin(WET)
    laps["slick"] = laps["Compound"].isin(["SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT", "SUPERHARD"])
    refs = pd.read_parquet(DRY_REFS_PATH)
    refs["SessionKey"] = refs["SessionKey"].astype(str)
    return laps, refs


def dry_ref(refs: pd.DataFrame, sk: str, circuit: str, season: int, min_laps: int = 100) -> tuple[float, str]:
    """Dry pace for one race: its own dry laps if there are enough; else the same circuit in
    the nearest season (cars change year to year, so nearer is better)."""
    own = refs[(refs["SessionKey"] == sk) & (refs["n"] >= min_laps)]
    if len(own):
        return float(own["ref"].iloc[0]), "own race"
    c = refs[(refs["Circuit"] == circuit) & (refs["n"] >= min_laps)].copy()
    if c.empty:
        return np.nan, "none"
    c["d"] = (c["Season"] - season).abs()
    c = c.sort_values(["d", "Season"])
    return float(c["ref"].iloc[0]), f"{circuit} {int(c['Season'].iloc[0])}"


def _green(r: pd.DataFrame) -> pd.DataFrame:
    return r[~r["IsPitInLap"] & ~r["IsPitOutLap"] & ~r["IsNeutralised"] & r["LapTime"].notna() & (r["LapNumber"] > 1)]


def race_summary(r: pd.DataFrame, ref: float) -> pd.DataFrame:
    """Per lap: share on wet tyres, median wet/slick lap time (% over dry pace), rain, neutralised."""
    g = _green(r)
    out = pd.DataFrame(index=pd.Index(sorted(r["LapNumber"].dropna().unique()), name="lap"))
    out["share_wet"] = r.groupby("LapNumber")["wet"].mean()
    out["wet_pct"] = (g[g["wet"]].groupby("LapNumber")["LapTime"].median() / ref - 1) * 100
    out["slick_pct"] = (g[g["slick"]].groupby("LapNumber")["LapTime"].median() / ref - 1) * 100
    out["n_wet"] = g[g["wet"]].groupby("LapNumber").size()
    out["n_slick"] = g[g["slick"]].groupby("LapNumber").size()
    out["rain"] = r.groupby("LapNumber")["Rainfall"].mean()
    out["neutral"] = r.groupby("LapNumber")["IsNeutralised"].any()
    return out


def _rel_time(r: pd.DataFrame) -> pd.DataFrame:
    """Seconds behind the field median at the start of each lap (lap × driver)."""
    T = r.pivot_table(index="LapNumber", columns="DriverNumber", values="t", aggfunc="first")
    return T.sub(T.median(axis=1), axis=0)


def switches(r: pd.DataFrame) -> pd.DataFrame:
    """Every slick↔wet change: driver, direction, first lap on the new tyre, the race's
    transition it belongs to, laps after that transition's signal lap, and the time gained
    vs the field median from the lap before the transition starts to 3 laps after it ends."""
    rows = []
    for drv, x in r.sort_values("LapNumber").groupby("DriverNumber"):
        k, L = x["wet"].to_numpy(), x["LapNumber"].to_numpy()
        ok = x["wet"].to_numpy() | x["slick"].to_numpy()
        for i in range(1, len(k)):
            if ok[i] and ok[i - 1] and k[i] != k[i - 1]:
                rows.append({"DriverNumber": drv, "Driver": x["Driver"].iloc[0], "dir": "to_wet" if k[i] else "to_slick",
                             "lap": int(L[i])})
    sw = pd.DataFrame(rows, columns=["DriverNumber", "Driver", "dir", "lap"])
    if sw.empty:
        return sw
    rel = _rel_time(r)
    n = int(r["TotalLaps"].iloc[0])
    out = []
    for d, s in sw.groupby("dir"):
        med = s["lap"].median()
        main = s[(s["lap"] - med).abs() <= TRANSITION_SPAN]
        lo, hi = int(main["lap"].min()), int(main["lap"].max())
        sig = signal_lap(r, d, lo, hi)
        L0, L1 = max(2, lo - 1), min(n, hi + 3)
        neutral = bool(r[(r["LapNumber"] >= lo) & (r["LapNumber"] <= hi)]["IsNeutralised"].any())
        for e in s.itertuples():
            in_main = abs(e.lap - med) <= TRANSITION_SPAN
            g0 = rel.at[L0, e.DriverNumber] if (L0 in rel.index and e.DriverNumber in rel.columns) else np.nan
            g1 = rel.at[L1, e.DriverNumber] if (L1 in rel.index and e.DriverNumber in rel.columns) else np.nan
            out.append({**e._asdict(), "main": in_main, "signal": sig, "offset": (e.lap - sig) if sig else np.nan,
                        "gain": float(g0 - g1) if in_main else np.nan, "transition_neutral": neutral})
    return pd.DataFrame(out).drop(columns="Index", errors="ignore")


def signal_lap(r: pd.DataFrame, direction: str, lo: int, hi: int) -> int | None:
    """First lap (from the transition's first switch) on which a car on the new tyre type
    laps faster than the median car still on the old one."""
    g = _green(r)
    new_wet = direction == "to_wet"
    for L in range(lo, hi + 4):
        x = g[g["LapNumber"] == L]
        new = x[x["wet"] == new_wet]["LapTime"]
        old = x[(x["wet"] != new_wet) & (x["wet"] | x["slick"])]["LapTime"]
        if len(new) and len(old) >= MIN_GROUP and new.min() < old.median():
            return L
    return None


def overlap_points(laps: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sk, r in laps.groupby("SessionKey"):
        ref, src = dry_ref(refs, sk, r["Circuit"].iloc[0], int(r["Season"].iloc[0]))
        s = race_summary(r, ref)
        rain3 = r.groupby("LapNumber")["Rainfall"].mean().rolling(3, min_periods=1).mean()
        tt = r.groupby("LapNumber")["TrackTemp"].mean()
        for L, x in s.iterrows():
            if x["n_wet"] >= MIN_GROUP and x["n_slick"] >= MIN_GROUP and not x["neutral"]:
                rows.append({"race": f"{r['Circuit'].iloc[0]} {int(r['Season'].iloc[0])}", "SessionKey": sk, "lap": int(L),
                             "wet_pct": x["wet_pct"], "slick_pct": x["slick_pct"], "delta": (x["slick_pct"] - x["wet_pct"]) * ref / 100,
                             "slick_faster": x["slick_pct"] < x["wet_pct"], "share_wet": x["share_wet"],
                             "rain3": rain3.get(L, np.nan), "track_temp": tt.get(L, np.nan), "ref_src": src,
                             "trend_wet": np.nan})
    p = pd.DataFrame(rows)
    return p


def evaluate_rules(p: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-race-out: fit a threshold on one feature (slicks faster below it) on all
    other races (each race weighted equally), test on the held-out race's overlap laps.
    Reported per feature: mean accuracy over races, and the baseline of predicting the
    other races' majority."""
    races = p["race"].unique()
    out = []
    for feat in ("slick_pct", "wet_pct", "rain3", "share_wet"):
        accs, thr = [], []
        q = p.dropna(subset=[feat])
        if q["race"].nunique() < 4:
            continue
        for r in q["race"].unique():
            tr, te = q[q["race"] != r], q[q["race"] == r]
            w = 1 / tr.groupby("race")["race"].transform("size")
            ts = np.unique(np.quantile(tr[feat], np.linspace(0, 1, 101)))
            best = max(ts, key=lambda t: float((((tr[feat] < t) == tr["slick_faster"]) * w).sum()))
            accs.append(float(((te[feat] < best) == te["slick_faster"]).mean()))
            thr.append(float(best))
        out.append({"feature": feat, "races": len(accs), "accuracy": float(np.mean(accs)),
                    "thr_min": float(np.min(thr)), "thr_max": float(np.max(thr))})
    base = [float((p[p["race"] == r]["slick_faster"] == (p[p["race"] != r]["slick_faster"].mean() > 0.5)).mean()) for r in races]
    out.append({"feature": "baseline (other races' majority)", "races": len(races), "accuracy": float(np.mean(base)),
                "thr_min": np.nan, "thr_max": np.nan})
    return pd.DataFrame(out)


def all_switches(laps: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for sk, r in laps.groupby("SessionKey"):
        s = switches(r)
        if len(s):
            frames.append(s.assign(SessionKey=sk, race=f"{r['Circuit'].iloc[0]} {int(r['Season'].iloc[0])}"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


if __name__ == "__main__":
    laps, refs = load()
    p = overlap_points(laps, refs)
    print(f"{laps['SessionKey'].nunique()} wet races; {len(p)} overlap laps in {p['race'].nunique()} races")
    print(evaluate_rules(p).round(3).to_string(index=False))
    sw = all_switches(laps)
    g = sw[sw["main"] & ~sw["transition_neutral"] & sw["offset"].notna()]
    for d, s in g.groupby("dir"):
        b = np.polyfit(s["offset"].clip(-3, 8), s["gain"], 1)[0]
        print(f"{d}: {len(s)} switches in {s['race'].nunique()} green transitions; gain per lap later vs the signal {b:+.2f} s")
