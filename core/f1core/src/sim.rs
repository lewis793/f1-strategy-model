//! Monte Carlo race simulation of the whole field with track position (port of
//! `f1strat/racesim.py`). Same rules; its own RNG (xoshiro256**), so individual runs differ
//! from numpy but the distributions match.

use crate::optimiser::{Grid, NC};
use crate::sc::ScParams;
use std::rc::Rc;

pub const SC_SPACING: f64 = 0.7;
pub const HOLD_GAP: f64 = 0.3;
pub const PASS_MARGIN: f64 = 0.15;
pub const REACT_LAPS: usize = 10;
pub const MIN_STINT: usize = 3;
pub const DIRTY_AIR_S: f64 = 1.5;

#[derive(Clone, Debug)]
pub struct Car {
    pub name: String,
    pub pace: f64,
    pub stints: Vec<(usize, usize, usize)>,
    pub ages: Vec<usize>,
    pub start_gap: f64,
    /// car-specific tyre correction per compound: (offset s, slope s per 10 laps of life)
    pub corr: Option<([f64; NC], [f64; NC])>,
}

#[derive(Clone, Debug)]
pub struct Overtake {
    pub logit: f64, // intercept + circuit + season terms
    pub b_adv: f64,
    pub b_gap: f64,
    pub lap_noise: f64,
}

/// (start, end, kind 1=SC 2=VSC 3=RED)
pub type Event = (usize, usize, usize);

pub struct Rng(u64, u64, u64, u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut next = || {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        };
        Rng(next(), next(), next(), next())
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let r = (self.1.wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.1 << 17;
        self.2 ^= self.0;
        self.3 ^= self.1;
        self.1 ^= self.2;
        self.0 ^= self.3;
        self.2 ^= t;
        self.3 = self.3.rotate_left(45);
        r
    }
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    #[inline]
    pub fn normal(&mut self) -> f64 {
        // Box–Muller
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Move the next stop to lap k0 (a neutralisation) if it was due within REACT_LAPS.
pub fn react(stints: &[(usize, usize, usize)], k0: usize) -> Vec<(usize, usize, usize)> {
    let mut new = stints.to_vec();
    for i in 0..stints.len().saturating_sub(1) {
        let (c, s, e) = stints[i];
        if s <= k0 && k0 <= e {
            if e - k0 <= REACT_LAPS && k0 + 1 >= s + MIN_STINT && e != k0 {
                new[i] = (c, s, k0);
                let (c2, _, e2) = new[i + 1];
                new[i + 1] = (c2, k0 + 1, e2);
            }
            break;
        }
    }
    new
}

struct Tables {
    delta: Vec<f64>,
    pit: Vec<f64>,
    inlap: Vec<bool>,
}

fn tables(car: &Car, grids: &[Option<Rc<Grid>>; NC], n: usize, pit_loss: f64, events: &[Event], pit_factor: &[f64; 3],
          reacts: bool) -> Tables {
    let mut stints = car.stints.clone();
    if reacts {
        let mut starts: Vec<usize> = events.iter().map(|e| e.0).collect();
        starts.sort_unstable();
        for k0 in starts {
            stints = react(&stints, k0); // a due stop moves to each neutralisation
        }
    }
    let ages = if car.ages.is_empty() { vec![0; stints.len()] } else { car.ages.clone() };
    let mut delta = vec![0.0; n + 1];
    for (&(c, s, e), &a) in stints.iter().zip(ages.iter()) {
        let g = grids[c].as_ref().or(grids[1].as_ref()).expect("no grid");
        let lmax = g.cols - 1;
        let (off, slope) = car.corr.map(|(o, sl)| (o[c], sl[c])).unwrap_or((0.0, 0.0));
        for lap in s..=e.min(n) {
            let life = (a + lap - s + 1).clamp(1, lmax);
            delta[lap] = g.at(lap, life) + off + slope * life as f64 / 10.0;
        }
    }
    let mut pit = vec![0.0; n + 1];
    let mut inlap = vec![false; n + 1];
    for &(_, _, e) in &stints[..stints.len() - 1] {
        if e <= n {
            pit[e] = pit_loss;
            inlap[e] = true;
        }
    }
    for &(k0, k1, kind) in events {
        for lap in k0..=k1.min(n) {
            delta[lap] = 0.0;
        }
        let f = pit_factor[kind - 1];
        let hi = k0.max(k1.saturating_sub(1)).min(n);
        for e in k0..=hi {
            if inlap[e] {
                pit[e] = pit_loss * f;
            }
        }
    }
    Tables { delta, pit, inlap }
}

pub const MAX_EVENTS: usize = 3;

/// Neutralisations per run: walks the race lap by lap with the hazard; after an event
/// ends another can start (at most MAX_EVENTS). Events start from lap 2 (the simulation
/// starts after lap 1).
pub fn sample_events(sc: &ScParams, n: usize, runs: usize, rng: &mut Rng, scale: f64) -> Vec<Vec<Event>> {
    sample_events_from(sc, n, runs, rng, scale, 1)
}

/// As [`sample_events`], for a simulation that starts after lap `first_lap`.
pub fn sample_events_from(sc: &ScParams, n: usize, runs: usize, rng: &mut Rng, scale: f64, first_lap: usize) -> Vec<Vec<Event>> {
    let hz = sc.lap_hazard(n, scale);
    (0..runs)
        .map(|_| {
            let u: Vec<f64> = (0..=n).map(|_| rng.uniform()).collect();
            let mut evs = vec![];
            let mut j = first_lap + 1;
            while j <= n && evs.len() < MAX_EVENTS {
                let mut acc = 0.0;
                let mut kind = None;
                for k in 0..3 {
                    acc += hz[k][j];
                    if u[j] < acc {
                        kind = Some(k);
                        break;
                    }
                }
                match kind {
                    Some(k) => {
                        let end = (j + sc.duration[k]).min(n);
                        evs.push((j, end, k + 1));
                        j = end + 1;
                    }
                    None => j += 1,
                }
            }
            evs
        })
        .collect()
}

pub struct SimResult {
    pub t: Vec<Vec<f64>>,     // runs × cars
    pub pos: Vec<Vec<usize>>, // runs × cars (1 = winner)
    pub lap_pos: Option<Vec<Vec<f64>>>, // runs × (laps+1), focus car
    pub passes: f64,
    pub held: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn simulate(cars: &[Car], grids: &[Option<Rc<Grid>>; NC], n: usize, pit_loss: f64, ov: &Overtake,
                sc: Option<&ScParams>, events: Option<&[Event]>, runs: usize, seed: u64, sc_scale: f64,
                traffic: bool, dirty: f64, focus: Option<usize>) -> SimResult {
    simulate_from(cars, grids, n, pit_loss, ov, sc, events, runs, seed, sc_scale, traffic, dirty, focus, 1)
}

/// As [`simulate`], starting from the end of lap `first_lap` (cars' `start_gap` = gap to the
/// leader then). Laps up to `first_lap` are history: only later laps, stops and events count.
#[allow(clippy::too_many_arguments)]
pub fn simulate_from(cars: &[Car], grids: &[Option<Rc<Grid>>; NC], n: usize, pit_loss: f64, ov: &Overtake,
                sc: Option<&ScParams>, events: Option<&[Event]>, runs: usize, seed: u64, sc_scale: f64,
                traffic: bool, dirty: f64, focus: Option<usize>, first_lap: usize) -> SimResult {
    let first_lap = first_lap.max(1);
    let nc = cars.len();
    let mut rng = Rng::new(seed);
    let pit_factor = sc.map(|s| s.pit_factor).unwrap_or([0.58, 0.79, 0.0]);
    let (run_events, reacts): (Vec<Vec<Event>>, bool) = match (events, sc) {
        (Some(ev), _) => (vec![ev.to_vec(); runs], false),
        (None, Some(s)) => (sample_events_from(s, n, runs, &mut rng, sc_scale, first_lap), true),
        (None, None) => (vec![vec![]; runs], false),
    };
    // distinct event lists -> per-car tables
    let mut keys: Vec<Vec<Event>> = vec![];
    let kidx: Vec<usize> = run_events
        .iter()
        .map(|e| match keys.iter().position(|k| k == e) {
            Some(i) => i,
            None => {
                keys.push(e.clone());
                keys.len() - 1
            }
        })
        .collect();
    let tabs: Vec<Vec<Tables>> = keys
        .iter()
        .map(|ev| cars.iter().map(|car| tables(car, grids, n, pit_loss, ev, &pit_factor, reacts)).collect())
        .collect();
    let nks: Vec<Vec<usize>> = keys
        .iter()
        .map(|ev| {
            let mut nk = vec![0usize; n + 1];
            for &(k0, k1, kind) in ev {
                for lap in k0..=k1.min(n) {
                    nk[lap] = kind;
                }
            }
            nk
        })
        .collect();
    let sd = ov.lap_noise;
    let mut all_t = Vec::with_capacity(runs);
    let mut all_pos = Vec::with_capacity(runs);
    let mut lap_pos_all = focus.map(|_| Vec::with_capacity(runs));
    let (mut n_pass, mut n_held) = (0usize, 0usize);
    let mut order: Vec<usize> = (0..nc).collect();
    for r in 0..runs {
        let tb = &tabs[kidx[r]];
        let nk = &nks[kidx[r]];
        let mut t: Vec<f64> = cars.iter().map(|c| c.start_gap + 0.15 * rng.normal()).collect();
        let mut lp = vec![0.0; n + 1];
        let mut free = vec![0.0; nc];
        let mut expected = vec![0.0; nc];
        for lap in (first_lap + 1)..=n {
            let green = nk[lap] == 0;
            for c in 0..nc {
                expected[c] = cars[c].pace + tb[c].delta[lap];
                let z = rng.normal();
                free[c] = t[c] + if green { expected[c] + sd * z } else { 0.0 } + tb[c].pit[lap];
            }
            let mut tn = free.clone();
            if traffic {
                order.sort_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap());
                let first = order[0];
                let (mut tail_t, mut tail_c) = (tn[first], first);
                for rank in 1..nc {
                    let i = order[rank];
                    let gap = t[i] - t[order[rank - 1]];
                    let j = tail_c;
                    let u = rng.uniform();
                    let busy = (tb[i].inlap[lap] ^ tb[j].inlap[lap]) || !green;
                    let cand = free[i] + if busy { 0.0 } else { dirty * ((DIRTY_AIR_S - gap) / DIRTY_AIR_S).clamp(0.0, 1.0) };
                    let conflict = !busy && cand < tail_t + HOLD_GAP;
                    let adv = (expected[j] - expected[i]).clamp(-3.0, 3.0);
                    let gap_j = (t[i] - t[j]).max(0.0);
                    let pp = 1.0 / (1.0 + (-(ov.logit + ov.b_adv * adv + ov.b_gap * gap_j)).exp());
                    let passed = u < pp;
                    let new = if conflict && passed {
                        cand.min(tail_t - PASS_MARGIN)
                    } else if conflict {
                        tail_t + HOLD_GAP
                    } else {
                        cand
                    };
                    tn[i] = new;
                    if conflict {
                        if passed { n_pass += 1 } else { n_held += 1 }
                    }
                    if new > tail_t {
                        tail_t = new;
                        tail_c = i;
                    }
                }
            }
            if nk[lap] == 1 || nk[lap] == 3 {
                let mut o: Vec<usize> = (0..nc).collect();
                o.sort_by(|&a, &b| tn[a].partial_cmp(&tn[b]).unwrap());
                let lead = tn[o[0]];
                for (rank, &c) in o.iter().enumerate() {
                    tn[c] = lead + SC_SPACING * rank as f64;
                }
            }
            t = tn;
            if let Some(f) = focus {
                lp[lap] = t.iter().filter(|&&x| x < t[f]).count() as f64 + 1.0;
            }
        }
        let mut o: Vec<usize> = (0..nc).collect();
        o.sort_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap());
        let mut pos = vec![0usize; nc];
        for (rank, &c) in o.iter().enumerate() {
            pos[c] = rank + 1;
        }
        all_t.push(t);
        all_pos.push(pos);
        if let Some(v) = lap_pos_all.as_mut() {
            v.push(lp);
        }
    }
    SimResult { t: all_t, pos: all_pos, lap_pos: lap_pos_all, passes: n_pass as f64 / runs as f64,
                held: n_held as f64 / runs as f64 }
}

/// numpy.percentile (linear interpolation).
pub fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}
