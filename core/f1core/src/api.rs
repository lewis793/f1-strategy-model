//! JSON-in / JSON-out entry points shared by the Python (PyO3) and browser (WASM) bindings.
//! Grids travel separately as one flat f64 buffer; `grids` in the JSON says where each
//! compound's (laps+1) × (lives+1) block starts.

use crate::optimiser::{compound_index, Grid, Optimiser, Scenario, Setup, Strategy, Window, ABBR, NAMES, NC};
use crate::sc::ScParams;
use crate::sim::{percentile, simulate_from, Car, Event, Overtake};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Deserialize, Clone)]
pub struct GridSpec {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    /// optional second block added × `temp_x` (track-temperature term)
    #[serde(default)]
    pub temp_offset: Option<usize>,
}

#[derive(Deserialize, Clone, Default)]
pub struct Correction {
    #[serde(default)]
    pub off: HashMap<String, f64>,
    #[serde(default)]
    pub slope: HashMap<String, f64>, // seconds per 10 laps of tyre life
    /// seconds at the end of the race, linear in race progress (lap / total); race-level only
    #[serde(default)]
    pub prog: HashMap<String, f64>,
}

fn d_min_stint() -> usize { 5 }
fn d_one() -> f64 { 1.0 }
fn d_true() -> bool { true }
fn d_nseq() -> usize { 12 }
fn d_spread() -> i64 { 8 }
fn d_step() -> i64 { 2 }
fn d_rows() -> usize { 30 }
fn d_fuel_eff() -> f64 { 0.033 }

#[derive(Deserialize, Clone)]
pub struct RaceIn {
    pub total: usize,
    pub pit_loss: f64,
    pub min_stops: usize,
    pub max_stops: usize,
    #[serde(default = "d_min_stint")]
    pub min_stint: usize,
    pub limits: HashMap<String, usize>,
    pub grids: HashMap<String, GridSpec>,
    #[serde(default)]
    pub inventory: Option<HashMap<String, Vec<usize>>>,
    #[serde(default)]
    pub start_tyre_age: usize,
    #[serde(default)]
    pub fuel_start_kg: f64,
    #[serde(default = "d_fuel_eff")]
    pub fuel_effect: f64,
    #[serde(default)]
    pub temp_x: f64,
    #[serde(default)]
    pub correction: Option<Correction>,
    #[serde(default)]
    pub sc: Option<ScParams>,
    #[serde(default = "d_one")]
    pub sc_scale: f64,
    #[serde(default = "d_true")]
    pub use_sc: bool,
    #[serde(default = "d_nseq")]
    pub n_seq: usize,
    #[serde(default = "d_spread")]
    pub spread: i64,
    #[serde(default = "d_step")]
    pub step: i64,
    #[serde(default = "d_rows")]
    pub rows: usize,
}

pub fn build_grids(race: &RaceIn, buf: &[f64]) -> Result<[Option<Rc<Grid>>; NC], String> {
    let mut grids: [Option<Rc<Grid>>; NC] = Default::default();
    for (name, spec) in &race.grids {
        let c = compound_index(name).ok_or(format!("unknown compound {name}"))?;
        let size = spec.rows * spec.cols;
        if spec.offset + size > buf.len() {
            return Err(format!("grid {name} outside buffer"));
        }
        let mut data = buf[spec.offset..spec.offset + size].to_vec();
        if let Some(to) = spec.temp_offset {
            if race.temp_x != 0.0 {
                for (i, v) in data.iter_mut().enumerate() {
                    *v += race.temp_x * buf[to + i];
                }
            }
        }
        if let Some(corr) = &race.correction {
            let off = corr.off.get(name).copied().unwrap_or(0.0);
            let slope = corr.slope.get(name).copied().unwrap_or(0.0);
            let prog = corr.prog.get(name).copied().unwrap_or(0.0);
            if off != 0.0 || slope != 0.0 || prog != 0.0 {
                let n = race.total.max(1) as f64;
                for lap in 0..spec.rows {
                    for life in 0..spec.cols {
                        data[lap * spec.cols + life] += off + slope * life as f64 / 10.0 + prog * lap as f64 / n;
                    }
                }
            }
        }
        grids[c] = Some(Rc::new(Grid { rows: spec.rows, cols: spec.cols, data }));
    }
    Ok(grids)
}

pub fn optimiser(race: &RaceIn, buf: &[f64]) -> Result<Optimiser, String> {
    let grids = build_grids(race, buf)?;
    let mut limits = [0usize; NC];
    for (k, v) in &race.limits {
        if let Some(c) = compound_index(k) {
            limits[c] = *v;
        }
    }
    let inventory = race.inventory.as_ref().map(|m| {
        let mut sets: [Vec<usize>; NC] = Default::default();
        for (k, v) in m {
            if let Some(c) = compound_index(k) {
                sets[c] = v.clone();
            }
        }
        sets
    });
    let setup = Setup { total: race.total, pit_loss: race.pit_loss, min_stops: race.min_stops, max_stops: race.max_stops,
                        min_stint: race.min_stint, limits, inventory, start_tyre_age: race.start_tyre_age,
                        fuel_start_kg: race.fuel_start_kg, fuel_effect: race.fuel_effect };
    Optimiser::new(setup, grids)
}

fn r3(x: f64) -> Value {
    if x.is_finite() { json!((x * 1000.0).round() / 1000.0) } else { Value::Null }
}

fn r3v(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| r3(x)).collect())
}

pub fn stints_json(st: &[(usize, usize, usize)]) -> Value {
    Value::Array(st.iter().map(|&(c, s, e)| json!([NAMES[c], s, e])).collect())
}

pub fn strategy_json(p: &Strategy) -> Value {
    json!({"label": p.label(), "name": p.name(), "stints": stints_json(&p.stints), "ages": p.ages, "time": if p.time.is_finite() { json!(p.time) } else { Value::Null }})
}

pub fn parse_stints(v: &Value) -> Result<Vec<(usize, usize, usize)>, String> {
    v.as_array()
        .ok_or("stints must be a list")?
        .iter()
        .map(|s| {
            let c = compound_index(s[0].as_str().unwrap_or("")).ok_or("bad compound")?;
            Ok((c, s[1].as_u64().ok_or("bad lap")? as usize, s[2].as_u64().ok_or("bad lap")? as usize))
        })
        .collect()
}

pub fn parse_plan(v: &Value) -> Result<Strategy, String> {
    let stints = parse_stints(&v["stints"])?;
    let ages: Vec<usize> = v["ages"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect())
        .unwrap_or_default();
    Ok(Strategy { stints, time: v["time"].as_f64().unwrap_or(0.0), ages })
}

pub fn parse_windows(v: &Value) -> Vec<Window> {
    v.as_array()
        .map(|a| a.iter().map(|w| (w[0].as_u64().unwrap_or(0) as usize, w[1].as_u64().unwrap_or(0) as usize,
                                   w[2].as_f64().unwrap_or(0.5))).collect())
        .unwrap_or_default()
}

fn scenarios_for(race: &RaceIn) -> Option<Vec<Scenario>> {
    if !race.use_sc {
        return None;
    }
    race.sc.as_ref().map(|s| s.scenarios(race.total, 2, race.sc_scale))
}

const KIND_NAMES: [&str; 4] = ["GREEN", "SC", "VSC", "RED"];

/// Everything the planner page needs (mirrors f1strat.webapi.planner).
pub fn planner(race: &RaceIn, buf: &[f64]) -> Result<Value, String> {
    let opt = optimiser(race, buf)?;
    if opt.comps.len() < 2 {
        return Ok(json!({"error": "Need sets of at least two dry compounds."}));
    }
    let scen = scenarios_for(race);
    let ranked = opt.optimise(scen.as_deref(), race.n_seq, race.spread, race.step);
    if ranked.is_empty() {
        return Ok(json!({"error": "No feasible strategy with these tyre sets."}));
    }
    // one row per label (by_sequence): best plan, first-stop window within 1 s, summed P(best)
    let mut order: Vec<String> = vec![];
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in ranked.iter().enumerate() {
        let lab = r.plan.label();
        if !groups.contains_key(&lab) {
            order.push(lab.clone());
        }
        groups.entry(lab).or_default().push(i);
    }
    let best_time = ranked[0].time;
    let green_best = ranked.iter().map(|r| r.green).fold(f64::INFINITY, f64::min);
    let green_first = opt.green_strategies().first().map(|s| s.time).unwrap_or(green_best);
    let fuel = opt.fuel_effects();
    let mut rows = vec![];
    for lab in order.iter().take(race.rows) {
        let idx = &groups[lab];
        let top = &ranked[idx[0]];
        let p = &top.plan;
        let mut row = json!({
            "label": lab, "name": p.name(), "stops": p.stops(), "pit_laps": p.pit_laps(),
            "stints": stints_json(&p.stints), "ages": p.ages, "gap": r3(top.time - best_time),
            "trace": {"delta": r3v(&opt.trace_deltas(p)), "fuel": r3v(&fuel)},
        });
        if scen.is_some() {
            let near: Vec<usize> = idx.iter().filter(|&&i| ranked[i].time <= top.time + 1.0)
                .filter_map(|&i| ranked[i].plan.pit_laps().first().copied()).collect();
            let window = if near.is_empty() { String::new() } else {
                format!("{}-{}", near.iter().min().unwrap(), near.iter().max().unwrap())
            };
            let pb: f64 = idx.iter().map(|&i| ranked[i].p_best).sum();
            row["green_gap"] = r3(top.green - green_first);
            row["p_best"] = r3(pb);
            row["window"] = json!(window);
            row["scenario_times"] = r3v(&top.scenario_times);
        }
        if p.stints.len() == 2 {
            let cur: Vec<(usize, f64)> = opt.one_stop_curve(p.stints[0].0, p.stints[1].0, (p.ages[0], p.ages[1]))
                .into_iter().filter(|x| x.1.is_finite()).collect();
            if !cur.is_empty() {
                let mn = cur.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
                row["window_curve"] = json!({"lap": cur.iter().map(|x| x.0).collect::<Vec<_>>(),
                                             "s": r3v(&cur.iter().map(|x| x.1 - mn).collect::<Vec<_>>())});
            }
        }
        rows.push(row);
    }
    let n = opt.n;
    let mut deg_laps: Vec<usize> = (0..11).map(|i| (1.0 + (n as f64 - 1.0) * i as f64 / 10.0).round() as usize).collect();
    deg_laps.dedup();
    let mut curves = serde_json::Map::new();
    for &c in &opt.comps {
        let mut m = serde_json::Map::new();
        for &lap in &deg_laps {
            m.insert(lap.to_string(), r3v(&opt.compound_curve(c, lap)));
        }
        curves.insert(NAMES[c].to_string(), Value::Object(m));
    }
    let mut limits = serde_json::Map::new();
    for &c in &opt.comps {
        limits.insert(NAMES[c].to_string(), json!(opt.limits[c]));
    }
    let mut out = json!({"strategies": rows, "deg": {"laps": deg_laps, "curves": curves}, "limits": limits});
    if let Some(s) = &race.sc {
        let fe = s.first_event(n, race.sc_scale);
        out["hazard"] = json!({"SC": r3v(&fe[0].iter().map(|x| x * 100.0).collect::<Vec<_>>()),
                               "VSC": r3v(&fe[1].iter().map(|x| x * 100.0).collect::<Vec<_>>()),
                               "RED": r3v(&fe[2].iter().map(|x| x * 100.0).collect::<Vec<_>>())});
        out["p_any"] = r3(s.p_any(n, race.sc_scale));
    }
    if let Some(sc) = &scen {
        out["scenarios"] = Value::Array(sc.iter().map(|s| json!({
            "kind": KIND_NAMES[s.kind], "start": if s.kind == 0 { Value::Null } else { json!(s.start) }, "weight": r3(s.weight)
        })).collect());
    }
    Ok(out)
}

fn add_corr(base: &Option<Correction>, rep: &Correction) -> Correction {
    let mut out = base.clone().unwrap_or_default();
    for (dst, src) in [(&mut out.off, &rep.off), (&mut out.slope, &rep.slope), (&mut out.prog, &rep.prog)] {
        for (k, v) in src {
            *dst.entry(k.clone()).or_insert(0.0) += v;
        }
    }
    out
}

/// Model uncertainty: re-run the optimiser once per bootstrap replicate (each given as a
/// correction to the main model) and summarise, per strategy label, the spread of its gap
/// to that replicate's best plan and its P(best) averaged over replicates (which then
/// covers both model uncertainty and safety-car scenarios).
pub fn uncertainty(race: &RaceIn, buf: &[f64], reps: &[Correction]) -> Result<Value, String> {
    let scen = scenarios_for(race);
    let mut gaps: HashMap<String, Vec<f64>> = HashMap::new();
    let mut pbest: HashMap<String, f64> = HashMap::new();
    let mut n_ok = 0usize;
    for rep in reps {
        let mut r = race.clone();
        r.correction = Some(add_corr(&race.correction, rep));
        let opt = optimiser(&r, buf)?;
        let ranked = opt.optimise(scen.as_deref(), r.n_seq, r.spread, r.step);
        if ranked.is_empty() {
            continue;
        }
        n_ok += 1;
        let best = ranked[0].time;
        let mut seen: HashMap<String, f64> = HashMap::new();
        for x in &ranked {
            let lab = x.plan.label();
            let e = seen.entry(lab.clone()).or_insert(f64::INFINITY);
            *e = e.min(x.time - best);
            *pbest.entry(lab).or_insert(0.0) += if scen.is_some() { x.p_best } else { 0.0 };
        }
        if scen.is_none() {
            *pbest.entry(ranked[0].plan.label()).or_insert(0.0) += 1.0;
        }
        for (lab, g) in seen {
            gaps.entry(lab).or_default().push(g);
        }
    }
    let nr = n_ok.max(1) as f64;
    let mut labels = serde_json::Map::new();
    for (lab, g) in &gaps {
        let mut v = g.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        labels.insert(lab.clone(), json!({
            "p_best": r3(pbest.get(lab).copied().unwrap_or(0.0) / nr),
            "gap_lo": r3(percentile(&v, 5.0)), "gap_mid": r3(percentile(&v, 50.0)), "gap_hi": r3(percentile(&v, 95.0)),
            "best_frac": r3(v.iter().filter(|&&x| x <= 1e-9).count() as f64 / nr), "n": v.len(),
        }));
    }
    Ok(json!({"replicates": n_ok, "labels": labels}))
}

/// Live re-planning from `lap` (next lap to be driven) given the race so far (`plan`:
/// stints driven, the current one containing `lap`) and current neutralisation windows.
pub fn live(race: &RaceIn, buf: &[f64], plan: &Value, lap: usize, windows: &Value) -> Result<Value, String> {
    let opt = optimiser(race, buf)?;
    let driven = parse_plan(plan)?;
    let mut next = 1;
    let last = driven.stints.len().saturating_sub(1);
    for (i, &(_, s, e)) in driven.stints.iter().enumerate() {
        if s != next || (e < s && i < last) {
            return Err(format!("live: stints must be contiguous from lap 1 (got a stint {s}-{e})"));
        }
        next = e + 1;
    }
    if lap < 1 || lap > race.total {
        return Err("live: lap must be within the race".into());
    }
    let win = parse_windows(windows);
    let scen = scenarios_for(race);
    let rows = opt.live_options(lap, &driven, &win, scen.as_deref());
    if rows.is_empty() {
        return Ok(json!({"options": [], "error": "no feasible remainder"}));
    }
    let best = rows[0].time;
    Ok(json!({"lap": lap, "options": rows.iter().take(race.rows).map(|r| {
        let next: Vec<usize> = r.plan.pit_laps().into_iter().filter(|&e| e + 1 >= lap).collect();
        json!({"label": r.plan.label(), "stints": stints_json(&r.plan.stints), "ages": r.plan.ages,
               "next_stops": next, "gap": r3(r.time - best), "time": r.time, "green": r3(r.green), "p_best": r3(r.p_best)})
    }).collect::<Vec<_>>()}))
}

/// Raw ranked plans (for parity tests and the Python Optimiser).
pub fn optimise_raw(race: &RaceIn, buf: &[f64]) -> Result<Value, String> {
    let opt = optimiser(race, buf)?;
    let scen = scenarios_for(race);
    let ranked = opt.optimise(scen.as_deref(), race.n_seq, race.spread, race.step);
    let green = opt.green_strategies();
    Ok(json!({
        "ranked": ranked.iter().map(|r| json!({"stints": stints_json(&r.plan.stints), "ages": r.plan.ages,
            "label": r.plan.label(), "time": r.time, "green": r.green, "p_best": r.p_best,
            "scenario_times": r.scenario_times})).collect::<Vec<_>>(),
        "green": green.iter().map(|p| json!({"stints": stints_json(&p.stints), "ages": p.ages, "time": p.time})).collect::<Vec<_>>(),
        "scenarios": scen.map(|s| s.iter().map(|x| json!([x.kind, x.start, x.end, x.pit_factor, x.weight])).collect::<Vec<_>>()),
    }))
}

pub fn hindsight(race: &RaceIn, buf: &[f64], windows: &Value) -> Result<Value, String> {
    let opt = optimiser(race, buf)?;
    Ok(opt.hindsight_best(&parse_windows(windows)).map(|p| strategy_json(&p)).unwrap_or(Value::Null))
}

pub fn replan(race: &RaceIn, buf: &[f64], plan: &Value, windows: &Value) -> Result<Value, String> {
    let opt = optimiser(race, buf)?;
    Ok(strategy_json(&opt.replan(&parse_plan(plan)?, &parse_windows(windows))))
}

/// Model's pre-race pick + hindsight best + re-planned pick for a past race (the replay page).
pub fn replay(race: &RaceIn, buf: &[f64], oracle: &RaceIn, windows: &Value) -> Result<Value, String> {
    let pre = planner(race, buf)?;
    let first = pre["strategies"].get(0).cloned().unwrap_or(Value::Null);
    if first.is_null() {
        return Ok(json!({"error": "no feasible strategy"}));
    }
    let o_opt = optimiser(oracle, buf)?;
    let win = parse_windows(windows);
    let plan = parse_plan(&first)?;
    let best = o_opt.hindsight_best(&win);
    // re-plan at each neutralisation in turn, knowing only that one (no hindsight)
    let mut sorted = win.clone();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut rp = plan.clone();
    for w in &sorted {
        rp = o_opt.replan(&rp, &[*w]);
    }
    Ok(json!({"pre": strategy_json(&plan), "best": best.map(|b| strategy_json(&b)), "replanned": strategy_json(&rp)}))
}

#[derive(Deserialize)]
pub struct CarIn {
    pub name: String,
    pub pace: f64,
    pub stints: Value,
    #[serde(default)]
    pub ages: Vec<usize>,
    pub start_gap: f64,
    /// optional car-specific tyre correction (e.g. the team terms of the lap model)
    #[serde(default)]
    pub correction: Option<Correction>,
}

fn corr_arrays(c: &Option<Correction>) -> Option<([f64; NC], [f64; NC])> {
    c.as_ref().map(|c| {
        let mut off = [0.0; NC];
        let mut slope = [0.0; NC];
        for k in 0..NC {
            off[k] = c.off.get(NAMES[k]).copied().unwrap_or(0.0);
            slope[k] = c.slope.get(NAMES[k]).copied().unwrap_or(0.0);
        }
        (off, slope)
    })
}

#[derive(Deserialize)]
pub struct OvertakeIn {
    pub logit: f64,
    pub b_adv: f64,
    pub b_gap: f64,
    pub lap_noise: f64,
}

fn d_runs() -> usize { 150 }
fn d_seed() -> u64 { 7 }
fn d_dirty() -> f64 { 0.49 }

#[derive(Deserialize)]
pub struct SimIn {
    pub race: RaceIn,
    pub cars: Vec<CarIn>,
    pub focus: usize,
    /// candidate strategies for the focus car: {label, stints, ages}
    pub plans: Vec<Value>,
    pub overtake: OvertakeIn,
    #[serde(default)]
    pub events: Option<Vec<(usize, usize, String)>>,
    #[serde(default = "d_runs")]
    pub runs: usize,
    #[serde(default = "d_seed")]
    pub seed: u64,
    #[serde(default = "d_true")]
    pub traffic: bool,
    #[serde(default = "d_dirty")]
    pub dirty: f64,
    /// start from the end of this lap (1 = race start after lap 1)
    #[serde(default = "d_first")]
    pub first_lap: usize,
}

fn d_first() -> usize { 1 }

/// Simulate the field once per candidate plan of the focus car (common random numbers).
pub fn simulate_field(sim: &SimIn, buf: &[f64]) -> Result<Value, String> {
    if sim.cars.is_empty() {
        return Err("simulate: no cars".into());
    }
    let grids = build_grids(&sim.race, buf)?;
    let n = sim.race.total;
    let ov = Overtake { logit: sim.overtake.logit, b_adv: sim.overtake.b_adv, b_gap: sim.overtake.b_gap,
                        lap_noise: sim.overtake.lap_noise };
    let base: Vec<Car> = sim.cars.iter().map(|c| Ok(Car { name: c.name.clone(), pace: c.pace,
        stints: parse_stints(&c.stints)?, ages: c.ages.clone(), start_gap: c.start_gap, corr: corr_arrays(&c.correction) }))
        .collect::<Result<_, String>>()?;
    let events: Option<Vec<Event>> = sim.events.as_ref().map(|ev| ev.iter().map(|(a, b, k)| {
        (*a, *b, match k.as_str() { "SC" => 1, "VSC" => 2, _ => 3 })
    }).collect());
    let sc = if sim.race.use_sc || events.is_some() { sim.race.sc.as_ref() } else { None };
    if sim.plans.is_empty() {
        // whole field as given: every car's mean finishing position (simulation check)
        let res = simulate_from(&base, &grids, n, sim.race.pit_loss, &ov, sc, events.as_deref(), sim.runs, sim.seed,
                           sim.race.sc_scale, sim.traffic, sim.dirty, None, sim.first_lap);
        let nr = res.pos.len() as f64;
        let mean_pos: Vec<f64> = (0..base.len()).map(|c| res.pos.iter().map(|r| r[c] as f64).sum::<f64>() / nr).collect();
        return Ok(json!({"names": base.iter().map(|c| c.name.clone()).collect::<Vec<_>>(), "mean_pos": mean_pos,
                         "passes": res.passes, "held": res.held}));
    }
    let mut rows = vec![];
    let mut means = vec![];
    for p in &sim.plans {
        let plan = parse_plan(p)?;
        let mut cars = base.clone();
        cars[sim.focus].stints = plan.stints.clone();
        cars[sim.focus].ages = plan.ages.clone();
        let res = simulate_from(&cars, &grids, n, sim.race.pit_loss, &ov, sc, events.as_deref(), sim.runs, sim.seed,
                           sim.race.sc_scale, sim.traffic, sim.dirty, Some(sim.focus), sim.first_lap);
        let pos: Vec<f64> = res.pos.iter().map(|r| r[sim.focus] as f64).collect();
        let tm: f64 = res.t.iter().map(|r| r[sim.focus]).sum::<f64>() / res.t.len() as f64;
        let lap = res.lap_pos.unwrap();
        let per_lap = |q: f64| -> Vec<f64> { (2..=n).map(|l| percentile(&lap.iter().map(|r| r[l]).collect::<Vec<_>>(), q)).collect() };
        let nr = pos.len() as f64;
        means.push(tm);
        rows.push(json!({
            "strategy": p["label"].as_str().unwrap_or(""), "label": plan.label(),
            "mean_pos": pos.iter().sum::<f64>() / nr, "median_pos": percentile(&pos, 50.0),
            "p10": percentile(&pos, 10.0), "p90": percentile(&pos, 90.0),
            "p_win": pos.iter().filter(|&&x| x == 1.0).count() as f64 / nr,
            "p_podium": pos.iter().filter(|&&x| x <= 3.0).count() as f64 / nr,
            "p_points": pos.iter().filter(|&&x| x <= 10.0).count() as f64 / nr,
            "time": tm, "time_only": p.get("gap").cloned().unwrap_or(Value::Null),
            "pos": pos, "passes": res.passes,
            "lap_p10": r3v(&per_lap(10.0)), "lap_p50": r3v(&per_lap(50.0)), "lap_p90": r3v(&per_lap(90.0)),
        }));
    }
    let mn = means.iter().cloned().fold(f64::INFINITY, f64::min);
    for r in rows.iter_mut() {
        let t = r["time"].as_f64().unwrap_or(0.0);
        r["time"] = r3(t - mn);
        for k in ["mean_pos", "p10", "p90", "median_pos", "p_win", "p_podium", "p_points", "passes"] {
            let v = r[k].as_f64().unwrap_or(f64::NAN);
            r[k] = r3(v);
        }
    }
    rows.sort_by(|a, b| {
        let ka = (a["mean_pos"].as_f64().unwrap_or(99.0), a["time"].as_f64().unwrap_or(0.0));
        let kb = (b["mean_pos"].as_f64().unwrap_or(99.0), b["time"].as_f64().unwrap_or(0.0));
        ka.partial_cmp(&kb).unwrap()
    });
    Ok(json!({"rows": rows}))
}

/// Entry point used by both bindings: `{"op": ..., ...}` + grid buffer → JSON string.
pub fn call(input: &str, buf: &[f64]) -> String {
    let res: Result<Value, String> = (|| {
        let v: Value = serde_json::from_str(input).map_err(|e| format!("bad json: {e}"))?;
        let op = v["op"].as_str().unwrap_or("");
        let race = || -> Result<RaceIn, String> { serde_json::from_value(v["race"].clone()).map_err(|e| format!("bad race: {e}")) };
        match op {
            "planner" => planner(&race()?, buf),
            "uncertainty" => {
                let reps: Vec<Correction> = serde_json::from_value(v["replicates"].clone()).map_err(|e| format!("bad replicates: {e}"))?;
                uncertainty(&race()?, buf, &reps)
            }
            "optimise" => optimise_raw(&race()?, buf),
            "hindsight" => hindsight(&race()?, buf, &v["windows"]),
            "replan" => replan(&race()?, buf, &v["plan"], &v["windows"]),
            "live" => live(&race()?, buf, &v["plan"], v["lap"].as_u64().ok_or("live: missing lap")? as usize, &v["windows"]),
            "replay" => {
                let oracle: RaceIn = serde_json::from_value(v["oracle"].clone()).map_err(|e| format!("bad oracle: {e}"))?;
                replay(&race()?, buf, &oracle, &v["windows"])
            }
            "simulate" => {
                let sim: SimIn = serde_json::from_value(v["sim"].clone()).map_err(|e| format!("bad sim: {e}"))?;
                simulate_field(&sim, buf)
            }
            "version" => Ok(json!({"version": env!("CARGO_PKG_VERSION"), "abbr": ABBR})),
            _ => Err(format!("unknown op {op}")),
        }
    })();
    match res {
        Ok(v) => v.to_string(),
        Err(e) => json!({"error": e}).to_string(),
    }
}
