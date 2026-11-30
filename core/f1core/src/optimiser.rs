//! Pit-stop optimiser on a tyre-delta grid. A line-for-line port of `f1strat/strategy.py`
//! (same DP, same tie-breaking: first minimum wins, assignments in lexicographic order),
//! so results match the Python reference to floating-point rounding.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

pub const NC: usize = 3; // SOFT, MEDIUM, HARD
pub const NAMES: [&str; NC] = ["SOFT", "MEDIUM", "HARD"];
pub const ABBR: [&str; NC] = ["S", "M", "H"];
pub const MAX_REACTION_STOPS: i64 = 2;
const INF: f64 = f64::INFINITY;
/// Costs within this many seconds are a tie (resolved to the earliest stop).
pub const TIE_EPS: f64 = 1e-9;

pub fn compound_index(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| *n == name)
}

/// Tyre delta for one compound: `rows` = laps + 1, `cols` = tyre lives + 1 (index 0 unused).
#[derive(Clone, Debug)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Grid {
    #[inline]
    pub fn at(&self, lap: usize, life: usize) -> f64 {
        self.data[lap * self.cols + life]
    }
}

/// A neutralised window: laps `start..=end`, stops in `start..end` cost `pit_factor` × a green stop.
pub type Window = (usize, usize, f64);

#[derive(Clone, Debug, PartialEq)]
pub struct Strategy {
    pub stints: Vec<(usize, usize, usize)>, // (compound, first lap, last lap)
    pub time: f64,
    pub ages: Vec<usize>,
}

impl Strategy {
    pub fn name(&self) -> String {
        self.stints.iter().map(|s| ABBR[s.0]).collect::<Vec<_>>().join("-")
    }
    pub fn label(&self) -> String {
        self.stints
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let a = self.ages.get(i).copied().unwrap_or(0);
                if a > 0 { format!("{}({})", ABBR[s.0], a) } else { ABBR[s.0].to_string() }
            })
            .collect::<Vec<_>>()
            .join("-")
    }
    pub fn stops(&self) -> usize {
        self.stints.len() - 1
    }
    pub fn pit_laps(&self) -> Vec<usize> {
        self.stints[..self.stints.len() - 1].iter().map(|s| s.2).collect()
    }
    pub fn lengths(&self) -> Vec<(usize, usize)> {
        self.stints.iter().map(|&(c, s, e)| (c, e - s + 1)).collect()
    }
}

#[derive(Clone, Debug)]
pub struct Setup {
    pub total: usize,
    pub pit_loss: f64,
    pub min_stops: usize, // effective (incl. sporting rules)
    pub max_stops: usize,
    pub min_stint: usize,
    pub limits: [usize; NC],
    pub inventory: Option<[Vec<usize>; NC]>,
    pub start_tyre_age: usize,
    pub fuel_start_kg: f64,
    pub fuel_effect: f64,
}

type WinKey = Vec<(usize, usize, u64)>;

fn win_key(w: &[Window]) -> WinKey {
    w.iter().map(|&(a, b, f)| (a, b, f.to_bits())).collect()
}

#[derive(Hash, PartialEq, Eq)]
struct RemKey {
    win: WinKey,
    k: usize,
    c: usize,
    life_k: usize,
    done_cap: usize,
    used: u8,
    left: Vec<Vec<usize>>,
    stops_left: i64,
    min_left: i64,
}

pub struct Optimiser {
    pub n: usize,
    pub l: usize,
    pub setup: Setup,
    pub comps: Vec<usize>,
    pub inv: [Vec<usize>; NC],
    pub first_extra: usize,
    pub grids: [Option<Rc<Grid>>; NC],
    pub limits: [usize; NC],
    cost_cache: RefCell<HashMap<(usize, usize, usize), Rc<Vec<f64>>>>,
    pit_cache: RefCell<HashMap<usize, Rc<Vec<f64>>>>,
    win_ids: RefCell<HashMap<WinKey, usize>>,
}

pub struct Scored {
    pub plan: Strategy,
    pub time: f64,
    pub green: f64,
    pub p_best: f64,
    pub scenario_times: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Scenario {
    pub kind: usize, // 0 green, 1 SC, 2 VSC, 3 RED
    pub start: usize,
    pub end: usize,
    pub pit_factor: f64,
    pub weight: f64,
}

impl Scenario {
    pub fn windows(&self) -> Vec<Window> {
        if self.kind == 0 { vec![] } else { vec![(self.start, self.end, self.pit_factor)] }
    }
}

impl Optimiser {
    pub fn new(setup: Setup, grids: [Option<Rc<Grid>>; NC]) -> Result<Self, String> {
        let n = setup.total;
        let (inv, first_extra): ([Vec<usize>; NC], usize) = match &setup.inventory {
            None => {
                let mut inv: [Vec<usize>; NC] = Default::default();
                for c in 0..NC {
                    if grids[c].is_some() {
                        inv[c] = vec![0; setup.max_stops + 1];
                    }
                }
                (inv, setup.start_tyre_age)
            }
            Some(sets) => {
                let mut inv: [Vec<usize>; NC] = Default::default();
                for c in 0..NC {
                    if grids[c].is_some() && !sets[c].is_empty() {
                        let mut a = sets[c].clone();
                        a.sort_unstable();
                        inv[c] = a;
                    }
                }
                (inv, 0)
            }
        };
        let comps: Vec<usize> = (0..NC).filter(|&c| !inv[c].is_empty()).collect();
        let max_age = inv.iter().flatten().copied().max().unwrap_or(0) + first_extra;
        let l = n + max_age + 1;
        for &c in &comps {
            let g = grids[c].as_ref().unwrap();
            if g.rows < n + 1 || g.cols < l + 1 {
                return Err(format!("grid for {} is {}x{}, need at least {}x{}", NAMES[c], g.rows, g.cols, n + 1, l + 1));
            }
        }
        let limits = setup.limits;
        Ok(Optimiser { n, l, setup, comps, inv, first_extra, grids, limits,
                       cost_cache: RefCell::new(HashMap::new()), pit_cache: RefCell::new(HashMap::new()),
                       win_ids: RefCell::new(HashMap::new()) })
    }

    #[inline]
    fn grid(&self, c: usize) -> &Grid {
        self.grids[c].as_ref().expect("compound without grid")
    }

    /// Delta with neutralised laps zeroed (everyone circulates at SC pace).
    #[inline]
    fn g(&self, c: usize, lap: usize, life: usize, win: &[Window]) -> f64 {
        if life >= 1 && win.iter().any(|&(k0, k1, _)| lap >= k0 && lap <= k1) {
            0.0
        } else {
            self.grid(c).at(lap, life)
        }
    }

    /// Small integer id per distinct window list (cheap cache keys).
    fn wid(&self, win: &[Window]) -> usize {
        let key = win_key(win);
        let mut m = self.win_ids.borrow_mut();
        let next = m.len();
        *m.entry(key).or_insert(next)
    }

    pub fn pitvec(&self, win: &[Window]) -> Rc<Vec<f64>> {
        let wid = self.wid(win);
        self.pitvec_w(win, wid)
    }

    fn pitvec_w(&self, win: &[Window], key: usize) -> Rc<Vec<f64>> {
        if let Some(p) = self.pit_cache.borrow().get(&key) {
            return p.clone();
        }
        let mut p = vec![self.setup.pit_loss; self.n + 1];
        for &(k0, k1, f) in win {
            let hi = std::cmp::max(k0, k1.saturating_sub(1));
            for e in k0..=hi.min(self.n) {
                p[e] = self.setup.pit_loss * f;
            }
        }
        let p = Rc::new(p);
        self.pit_cache.borrow_mut().insert(key, p.clone());
        p
    }

    /// C[s, e] = summed delta for a stint on laps s..=e on a set of age `age0` (+inf if infeasible).
    pub fn costs(&self, c: usize, age0: usize, win: &[Window]) -> Rc<Vec<f64>> {
        let wid = self.wid(win);
        self.costs_w(c, age0, win, wid)
    }

    fn costs_w(&self, c: usize, age0: usize, win: &[Window], wid: usize) -> Rc<Vec<f64>> {
        let key = (c, age0, wid);
        if let Some(m) = self.cost_cache.borrow().get(&key) {
            return m.clone();
        }
        let n = self.n;
        let w = n + 1;
        let mut m = vec![INF; w * w];
        let limit = self.limits[c];
        for s in 1..=n {
            let nn = n - s + 1;
            let len = nn.min(self.l.saturating_sub(age0));
            let mut acc = 0.0;
            for t in 0..len {
                acc += self.g(c, s + t, age0 + 1 + t, win);
                let length = t + 1;
                let ok = length >= self.setup.min_stint && age0 + length <= limit;
                m[s * w + s + t] = if ok { acc } else { INF };
            }
        }
        let m = Rc::new(m);
        self.cost_cache.borrow_mut().insert(key, m.clone());
        m
    }

    /// Cost of continuing the current set from lap k to each end lap e.
    fn row(&self, c: usize, life_k: usize, k: usize, done: usize, win: &[Window]) -> Vec<f64> {
        let n = self.n;
        let mut row = vec![INF; n + 1];
        let a = (n as i64) - (k as i64) + 1;
        let b = (self.l as i64) - (life_k as i64) + 1;
        let nn = a.min(b);
        if nn <= 0 {
            return row;
        }
        let mut acc = 0.0;
        for t in 0..nn as usize {
            acc += self.g(c, k + t, life_k + t, win);
            let length = t + 1;
            let ok = done + length >= self.setup.min_stint && life_k - 1 + length <= self.limits[c];
            row[k + t] = if ok { acc } else { INF };
        }
        row
    }

    /// Best completion from lap k: current set costs `row0`, then one stint per (compound, age) in `tail`.
    fn solve(&self, k: usize, row0: &[f64], tail: &[(usize, usize)], win: &[Window])
             -> Option<(f64, Vec<(Option<usize>, usize, usize)>)> {
        let n = self.n;
        let w = n + 1;
        let wid = self.wid(win);
        let pit = self.pitvec_w(win, wid);
        let mut best = row0.to_vec();
        let mut back: Vec<Vec<usize>> = Vec::with_capacity(tail.len());
        let mut bp = vec![0.0; n];
        let mut fin: Vec<usize> = Vec::with_capacity(n);
        for (t, &(c, a)) in tail.iter().enumerate() {
            let cm = self.costs_w(c, a, win, wid);
            fin.clear();
            for i in 0..n {
                bp[i] = best[i] + pit[i];
                if bp[i].is_finite() {
                    fin.push(i);
                }
            }
            let mut nb = vec![INF; w];
            let mut arg = vec![1usize; w];
            // Only the race end matters for the last stint. A stint starting at i+1 can only end
            // at j >= i+1 (C is +inf otherwise), and +inf candidates never win, so skipping
            // them leaves every finite optimum (and its first-minimum tie-break) unchanged.
            let js = if t + 1 == tail.len() { n..w } else { 0..w };
            for j in js {
                let mut mn = INF;
                for &i in &fin {
                    if i + 1 > j {
                        break;
                    }
                    let v = bp[i] + cm[(i + 1) * w + j];
                    if v < mn {
                        mn = v;
                    }
                }
                if mn.is_finite() {
                    // Ties within TIE_EPS go to the earliest stop, so float noise can never decide
                    // between equivalent plans (same rule in the Python reference).
                    for &i in &fin {
                        let v = bp[i] + cm[(i + 1) * w + j];
                        if v <= mn + TIE_EPS {
                            nb[j] = v;
                            arg[j] = i + 1;
                            break;
                        }
                    }
                }
            }
            best = nb;
            back.push(arg);
        }
        let total = best[n];
        if !total.is_finite() {
            return None;
        }
        let mut segs = Vec::with_capacity(tail.len() + 1);
        let mut end = n;
        for (idx, &(c, _)) in tail.iter().enumerate().rev() {
            let s = back[idx][end];
            segs.push((Some(c), s, end));
            end = s - 1;
        }
        segs.push((None, k, end));
        segs.reverse();
        Some((total, segs))
    }

    /// Distinct ways to give each stint of `seq` a set (freshest sets only), lexicographic.
    pub fn assignments(&self, seq: &[usize]) -> Vec<Vec<usize>> {
        let mut need = [0usize; NC];
        for &c in seq {
            need[c] += 1;
        }
        for c in 0..NC {
            if need[c] > 0 && self.inv[c].len() < need[c] {
                return vec![];
            }
        }
        let mut perms: [Vec<Vec<usize>>; NC] = Default::default();
        for c in 0..NC {
            if need[c] > 0 {
                let fresh = self.inv[c][..need[c]].to_vec();
                perms[c] = distinct_permutations(&fresh);
            }
        }
        let used: Vec<usize> = (0..NC).filter(|&c| need[c] > 0).collect();
        let mut out = BTreeSet::new();
        let mut idx = vec![0usize; used.len()];
        loop {
            let mut pos = [0usize; NC];
            let mut tup = Vec::with_capacity(seq.len());
            for &c in seq {
                let u = used.iter().position(|&x| x == c).unwrap();
                tup.push(perms[c][idx[u]][pos[c]]);
                pos[c] += 1;
            }
            out.insert(tup);
            // odometer over the per-compound permutation lists
            let mut d = used.len();
            loop {
                if d == 0 {
                    return out.into_iter().collect();
                }
                d -= 1;
                idx[d] += 1;
                if idx[d] < perms[used[d]].len() {
                    break;
                }
                idx[d] = 0;
            }
        }
    }

    pub fn best_for_sequence(&self, seq: &[usize], first_end: Option<usize>) -> Option<Strategy> {
        let mut best: Option<Strategy> = None;
        for ages in self.assignments(seq) {
            let a0 = ages[0] + self.first_extra;
            let mut row0 = self.row(seq[0], a0 + 1, 1, 0, &[]);
            if let Some(fe) = first_end {
                let keep = row0[fe];
                row0 = vec![INF; self.n + 1];
                row0[fe] = keep;
            }
            let tail: Vec<(usize, usize)> = seq[1..].iter().copied().zip(ages[1..].iter().copied()).collect();
            if let Some((cost, segs)) = self.solve(1, &row0, &tail, &[]) {
                let mut stints = vec![(seq[0], 1, segs[0].2)];
                stints.extend(segs[1..].iter().map(|&(c, s, e)| (c.unwrap(), s, e)));
                let mut st_ages = vec![a0];
                st_ages.extend_from_slice(&ages[1..]);
                let st = Strategy { stints, time: cost, ages: st_ages };
                if best.as_ref().map_or(true, |b| st.time < b.time) {
                    best = Some(st);
                }
            }
        }
        best
    }

    pub fn sequences(&self) -> Vec<Vec<usize>> {
        let mut out = vec![];
        let lo = self.setup.min_stops;
        let hi = self.setup.max_stops.max(lo);
        for stops in lo..=hi {
            for seq in product(&self.comps, stops + 1) {
                if distinct(&seq) >= 2 {
                    out.push(seq);
                }
            }
        }
        out
    }

    pub fn green_strategies(&self) -> Vec<Strategy> {
        let mut rows: Vec<Strategy> = self.sequences().iter().filter_map(|s| self.best_for_sequence(s, None)).collect();
        rows.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
        rows
    }

    fn remainder(&self, k: usize, plan: &Strategy, win: &[Window], memo: &mut HashMap<RemKey, f64>) -> f64 {
        let i = plan.stints.iter().position(|&(_, s, e)| s <= k && k <= e).expect("lap outside plan");
        let (c, s_i, _) = plan.stints[i];
        let a_i = plan.ages.get(i).copied().unwrap_or(0);
        let life_k = a_i + (k - s_i) + 1;
        let mut used = 0u8;
        for j in 0..=i {
            used |= 1 << plan.stints[j].0;
        }
        let mut left: Vec<Vec<usize>> = (0..NC).map(|cc| self.inv[cc].clone()).collect();
        for j in 0..=i {
            let cc = plan.stints[j].0;
            let aj = plan.ages.get(j).copied().unwrap_or(0) as i64 - if j == 0 { self.first_extra as i64 } else { 0 };
            if let Some(p) = left[cc].iter().position(|&x| x as i64 == aj) {
                left[cc].remove(p);
            } else if !left[cc].is_empty() {
                left[cc].remove(0);
            }
        }
        let stops_left = self.setup.max_stops as i64 - i as i64;
        let min_left = self.setup.min_stops as i64 - i as i64;
        let key = RemKey { win: win_key(win), k, c, life_k, done_cap: (k - s_i).min(self.setup.min_stint),
                           used, left: left.clone(), stops_left, min_left };
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let row0 = self.row(c, life_k, k, k - s_i, win);
        let mut best = INF;
        let lo = min_left.max(0);
        let hi = stops_left.min(MAX_REACTION_STOPS);
        let mut nn = lo;
        while nn <= hi {
            for tail in product(&self.comps, nn as usize) {
                let mut u = used;
                for &t in &tail {
                    u |= 1 << t;
                }
                if u.count_ones() < 2 {
                    continue;
                }
                let mut avail = left.clone();
                let mut aged = Vec::with_capacity(tail.len());
                let mut ok = true;
                for &cc in &tail {
                    if avail[cc].is_empty() {
                        ok = false;
                        break;
                    }
                    aged.push((cc, avail[cc].remove(0)));
                }
                if !ok {
                    continue;
                }
                if let Some((v, _)) = self.solve(k, &row0, &aged, win) {
                    if v < best {
                        best = v;
                    }
                }
            }
            nn += 1;
        }
        memo.insert(key, best);
        best
    }

    /// `plan` with its time under `win` (plans parsed from JSON carry no time).
    fn timed(&self, plan: &Strategy, win: &[Window]) -> Strategy {
        let t = self.evaluate(&plan.lengths(), Some(&plan.ages), win).map(|s| s.time).unwrap_or(f64::NAN);
        Strategy { time: t, ..plan.clone() }
    }

    /// Full strategy driven: `plan` until the first neutralisation, then the best reaction.
    pub fn replan(&self, plan: &Strategy, win: &[Window]) -> Strategy {
        if win.is_empty() {
            return self.timed(plan, win);
        }
        let k = win.iter().map(|w| w.0).min().unwrap();
        let i = match plan.stints.iter().position(|&(_, s, e)| s <= k && k <= e) { Some(i) => i, None => return self.timed(plan, win) };
        let (c, s_i, _) = plan.stints[i];
        let ages = if plan.ages.is_empty() { vec![0; plan.stints.len()] } else { plan.ages.clone() };
        let life_k = ages[i] + (k - s_i) + 1;
        let mut used = 0u8;
        for j in 0..=i {
            used |= 1 << plan.stints[j].0;
        }
        let mut left: Vec<Vec<usize>> = (0..NC).map(|cc| self.inv[cc].clone()).collect();
        for j in 0..=i {
            let cc = plan.stints[j].0;
            let aj = ages[j] as i64 - if j == 0 { self.first_extra as i64 } else { 0 };
            if let Some(p) = left[cc].iter().position(|&x| x as i64 == aj) {
                left[cc].remove(p);
            } else if !left[cc].is_empty() {
                left[cc].remove(0);
            }
        }
        let stops_left = self.setup.max_stops as i64 - i as i64;
        let min_left = self.setup.min_stops as i64 - i as i64;
        let row0 = self.row(c, life_k, k, k - s_i, win);
        let mut best = INF;
        let mut best_res: Option<(Vec<(Option<usize>, usize, usize)>, Vec<(usize, usize)>)> = None;
        let mut nn = min_left.max(0);
        while nn <= stops_left.min(MAX_REACTION_STOPS) {
            for tail in product(&self.comps, nn as usize) {
                let mut u = used;
                for &t in &tail {
                    u |= 1 << t;
                }
                if u.count_ones() < 2 {
                    continue;
                }
                let mut count = [0usize; NC];
                for &t in &tail {
                    count[t] += 1;
                }
                if (0..NC).any(|cc| count[cc] > left[cc].len()) {
                    continue;
                }
                let mut avail = left.clone();
                let aged: Vec<(usize, usize)> = tail.iter().map(|&cc| (cc, avail[cc].remove(0))).collect();
                if let Some((v, segs)) = self.solve(k, &row0, &aged, win) {
                    if v < best {
                        best = v;
                        best_res = Some((segs, aged));
                    }
                }
            }
            nn += 1;
        }
        let Some((segs, aged)) = best_res else { return self.timed(plan, win) };
        let mut stints: Vec<(usize, usize, usize)> = plan.stints[..i].to_vec();
        stints.push((c, s_i, segs[0].2));
        stints.extend(segs[1..].iter().map(|&(cc, s, e)| (cc.unwrap(), s, e)));
        let mut new_ages = ages[..=i].to_vec();
        new_ages.extend(aged.iter().map(|&(_, a)| a));
        let lengths: Vec<(usize, usize)> = stints.iter().map(|&(cc, s, e)| (cc, e - s + 1)).collect();
        let t = self.evaluate(&lengths, Some(&new_ages), win).map(|s| s.time).unwrap_or(f64::NAN);
        Strategy { stints, time: t, ages: new_ages }
    }

    /// Live re-planning. `driven` is the race so far: its stints up to and including the
    /// current one, which must contain `lap` (the next lap to be driven; laps before it are
    /// history, the current stint's planned end is ignored). Returns one option per
    /// remaining tyre sequence (sets and stops left, two-compound rule), each with its best
    /// pit laps, as full-race plans. With `scenarios` and no current neutralisation they are
    /// ranked by expected time over safety-car scenarios that start after `lap` (re-planning
    /// at the event, as pre-race); otherwise by time with the current windows `win`.
    pub fn live_options(&self, lap: usize, driven: &Strategy, win: &[Window], scenarios: Option<&[Scenario]>) -> Vec<Scored> {
        let k = lap;
        let Some(i) = driven.stints.iter().position(|&(_, s, e)| s <= k && k <= e.max(s)) else { return vec![] };
        let (c, s_i, _) = driven.stints[i];
        let ages = if driven.ages.is_empty() { vec![0; driven.stints.len()] } else { driven.ages.clone() };
        let life_k = ages[i] + (k - s_i) + 1;
        let mut used = 0u8;
        for j in 0..=i {
            used |= 1 << driven.stints[j].0;
        }
        let mut left: Vec<Vec<usize>> = (0..NC).map(|cc| self.inv[cc].clone()).collect();
        for j in 0..=i {
            let cc = driven.stints[j].0;
            let aj = ages[j] as i64 - if j == 0 { self.first_extra as i64 } else { 0 };
            if let Some(q) = left[cc].iter().position(|&x| x as i64 == aj) {
                left[cc].remove(q);
            } else if !left[cc].is_empty() {
                left[cc].remove(0);
            }
        }
        let stops_left = self.setup.max_stops as i64 - i as i64;
        let min_left = self.setup.min_stops as i64 - i as i64;
        let row0 = self.row(c, life_k, k, k - s_i, win);
        let mut plans: Vec<Strategy> = vec![];
        let mut nn = min_left.max(0);
        while nn <= stops_left.max(0) {
            for tail in product(&self.comps, nn as usize) {
                let mut u = used;
                for &t in &tail {
                    u |= 1 << t;
                }
                if u.count_ones() < 2 {
                    continue;
                }
                let mut count = [0usize; NC];
                for &t in &tail {
                    count[t] += 1;
                }
                if (0..NC).any(|cc| count[cc] > left[cc].len()) {
                    continue;
                }
                let mut avail = left.clone();
                let aged: Vec<(usize, usize)> = tail.iter().map(|&cc| (cc, avail[cc].remove(0))).collect();
                if let Some((v, segs)) = self.solve(k, &row0, &aged, win) {
                    let mut stints: Vec<(usize, usize, usize)> = driven.stints[..i].to_vec();
                    stints.push((c, s_i, segs[0].2));
                    stints.extend(segs[1..].iter().map(|&(cc, s, e)| (cc.unwrap(), s, e)));
                    let mut new_ages = ages[..=i].to_vec();
                    new_ages.extend(aged.iter().map(|&(_, a)| a));
                    plans.push(Strategy { stints, time: v, ages: new_ages });
                }
            }
            nn += 1;
        }
        if plans.is_empty() {
            return vec![];
        }
        // time of the remainder (from lap k on): the ranking without future scenarios
        let rem: Vec<f64> = plans.iter().map(|p| p.time).collect();
        let future: Vec<Scenario> = match scenarios {
            Some(sc) if win.is_empty() => {
                let f: Vec<Scenario> = sc.iter().filter(|x| x.kind == 0 || x.start > k).cloned().collect();
                if f.iter().any(|x| x.kind != 0) { f } else { vec![] }
            }
            _ => vec![],
        };
        let mut rows: Vec<Scored> = if future.is_empty() {
            plans.into_iter().zip(rem).map(|(p, r)| Scored { time: r, green: r, p_best: 0.0, scenario_times: vec![], plan: p }).collect()
        } else {
            // condition on no event before lap k: green keeps the leftover probability mass
            let ev_mass: f64 = future.iter().filter(|x| x.kind != 0).map(|x| x.weight).sum();
            let mut fut = future.clone();
            for x in fut.iter_mut() {
                if x.kind == 0 {
                    x.weight = (1.0 - ev_mass).max(0.0);
                }
            }
            let t = self.expected(&plans, &fut);
            let wsum: f64 = fut.iter().map(|x| x.weight).sum::<f64>().max(1e-12);
            let mut pb = vec![0.0; plans.len()];
            for j in 0..fut.len() {
                let mut bi = 0;
                for q in 1..plans.len() {
                    if t[q][j] < t[bi][j] {
                        bi = q;
                    }
                }
                pb[bi] += fut[j].weight;
            }
            // full-race times share the driven prefix; express them as remainder times
            let gi = fut.iter().position(|x| x.kind == 0).unwrap_or(0);
            let offset = t.iter().zip(&rem).map(|(r, b)| r[gi] - b).fold(f64::INFINITY, f64::min);
            plans.into_iter().enumerate().map(|(q, p)| {
                let exp: f64 = t[q].iter().zip(&fut).map(|(x, sc)| x * sc.weight).sum::<f64>() / wsum;
                Scored { time: exp - offset, green: rem[q], p_best: pb[q] / wsum, scenario_times: t[q].clone(), plan: p }
            }).collect()
        };
        rows.retain(|r| r.time.is_finite());              // infeasible remainders
        rows.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
        rows
    }

    fn candidate_plans(&self, green: &[Strategy], n_seq: usize, spread: i64, step: i64) -> Vec<Strategy> {
        let mut plans = vec![];
        let mut seen: BTreeSet<(Vec<(usize, usize, usize)>, Vec<usize>)> = BTreeSet::new();
        for st in green.iter().take(n_seq) {
            let seq: Vec<usize> = st.stints.iter().map(|s| s.0).collect();
            let mut d = -spread;
            while d <= spread {
                let fe = st.stints[0].2 as i64 + d;
                if d != 0 && !(1 <= fe && fe < self.n as i64) {
                    d += step;
                    continue;
                }
                let p = if d == 0 { Some(st.clone()) } else { self.best_for_sequence(&seq, Some(fe as usize)) };
                if let Some(p) = p {
                    let key = (p.stints.clone(), p.ages.clone());
                    if seen.insert(key) {
                        plans.push(p);
                    }
                }
                d += step;
            }
        }
        plans
    }

    /// Race time of each plan in each scenario (plans × scenarios), re-planning at the event.
    pub fn expected(&self, plans: &[Strategy], scenarios: &[Scenario]) -> Vec<Vec<f64>> {
        let mut memo = HashMap::new();
        let green: Vec<f64> = plans
            .iter()
            .map(|p| self.evaluate(&p.lengths(), Some(&p.ages), &[]).map(|s| s.time).unwrap_or(f64::NAN))
            .collect();
        let prefix: Vec<Vec<f64>> = plans
            .iter()
            .map(|p| {
                let deltas = self.trace_deltas(p);
                let mut pits = vec![0.0; self.n + 2];
                for e in p.pit_laps() {
                    pits[e] += self.setup.pit_loss;
                }
                let mut out = vec![0.0; self.n + 1];
                let (mut cd, mut cp) = (0.0, 0.0);
                for j in 1..=self.n {
                    cd += deltas[j - 1];
                    cp += pits[j];
                    out[j] = cd + cp;
                }
                out
            })
            .collect();
        let mut t = vec![vec![0.0; scenarios.len()]; plans.len()];
        for (j, sc) in scenarios.iter().enumerate() {
            let win = sc.windows();
            for (i, p) in plans.iter().enumerate() {
                if win.is_empty() {
                    t[i][j] = green[i];
                } else {
                    let k = win.iter().map(|w| w.0).min().unwrap();
                    t[i][j] = prefix[i][k - 1] + self.remainder(k, p, &win, &mut memo);
                }
            }
        }
        t
    }

    pub fn hindsight_best(&self, win: &[Window]) -> Option<Strategy> {
        let mut best: Option<Strategy> = None;
        for seq in self.sequences() {
            for ages in self.assignments(&seq) {
                let a0 = ages[0] + self.first_extra;
                let row0 = self.row(seq[0], a0 + 1, 1, 0, win);
                let tail: Vec<(usize, usize)> = seq[1..].iter().copied().zip(ages[1..].iter().copied()).collect();
                if let Some((cost, segs)) = self.solve(1, &row0, &tail, win) {
                    if best.as_ref().map_or(true, |b| cost < b.time) {
                        let mut stints = vec![(seq[0], 1, segs[0].2)];
                        stints.extend(segs[1..].iter().map(|&(c, s, e)| (c.unwrap(), s, e)));
                        let mut st_ages = vec![a0];
                        st_ages.extend_from_slice(&ages[1..]);
                        best = Some(Strategy { stints, time: cost, ages: st_ages });
                    }
                }
            }
        }
        best
    }

    /// Ranked plans. With scenarios: expected time over them (+ P(best)); otherwise green time.
    pub fn optimise(&self, scenarios: Option<&[Scenario]>, n_seq: usize, spread: i64, step: i64) -> Vec<Scored> {
        let green = self.green_strategies();
        if green.is_empty() {
            return vec![];
        }
        let Some(scen) = scenarios else {
            return green.into_iter().map(|p| Scored { time: p.time, green: p.time, p_best: 0.0,
                                                          scenario_times: vec![], plan: p }).collect();
        };
        let plans = self.candidate_plans(&green, n_seq, spread, step);
        let t = self.expected(&plans, scen);
        let wsum: f64 = scen.iter().map(|s| s.weight).sum();
        let mut p_best = vec![0.0; plans.len()];
        for j in 0..scen.len() {
            let mut bi = 0;
            for i in 1..plans.len() {
                if t[i][j] < t[bi][j] {
                    bi = i;
                }
            }
            p_best[bi] += scen[j].weight;
        }
        let mut rows: Vec<Scored> = plans
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let exp: f64 = t[i].iter().zip(scen).map(|(x, s)| x * s.weight).sum::<f64>() / wsum;
                Scored { green: p.time, time: exp, p_best: p_best[i] / wsum, scenario_times: t[i].clone(), plan: p }
            })
            .collect();
        rows.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
        rows
    }

    pub fn evaluate(&self, lengths: &[(usize, usize)], ages: Option<&[usize]>, win: &[Window]) -> Result<Strategy, String> {
        let total: usize = lengths.iter().map(|x| x.1).sum();
        if total != self.n {
            return Err(format!("stint laps sum to {}, race has {}", total, self.n));
        }
        let ages: Vec<usize> = match ages {
            Some(a) => a.to_vec(),
            None => std::iter::once(self.first_extra).chain(std::iter::repeat(0).take(lengths.len() - 1)).collect(),
        };
        let pit = self.pitvec(win);
        let (mut lap, mut tot) = (1usize, 0.0);
        let mut spans = vec![];
        for (i, (&(c, n), &a)) in lengths.iter().zip(ages.iter()).enumerate() {
            if a + n > self.l {
                return Err("set too old for the grid".into());
            }
            let mut s = 0.0;
            for t in 0..n {
                s += self.g(c, lap + t, a + 1 + t, win);
            }
            tot += s;
            spans.push((c, lap, lap + n - 1));
            lap += n;
            if i < lengths.len() - 1 {
                tot += pit[lap - 1];
            }
        }
        Ok(Strategy { stints: spans, time: tot, ages })
    }

    /// Per-lap tyre delta (unmasked) along a plan.
    pub fn trace_deltas(&self, plan: &Strategy) -> Vec<f64> {
        let ages = if plan.ages.is_empty() {
            let mut a = vec![self.first_extra];
            a.extend(std::iter::repeat(0).take(plan.stints.len() - 1));
            a
        } else {
            plan.ages.clone()
        };
        let mut out = Vec::with_capacity(self.n);
        for (&(c, s, e), &a) in plan.stints.iter().zip(ages.iter()) {
            for lap in s..=e {
                out.push(self.grid(c).at(lap, a + lap - s + 1));
            }
        }
        out
    }

    pub fn fuel_effects(&self) -> Vec<f64> {
        (1..=self.n)
            .map(|lap| self.setup.fuel_start_kg * (1.0 - (lap as f64 - 1.0) / self.n as f64) * self.setup.fuel_effect)
            .collect()
    }

    pub fn one_stop_curve(&self, first: usize, second: usize, ages: (usize, usize)) -> Vec<(usize, f64)> {
        let c1 = self.costs(first, ages.0 + self.first_extra, &[]);
        let c2 = self.costs(second, ages.1, &[]);
        let w = self.n + 1;
        (1..self.n).map(|p| (p, c1[w + p] + c2[(p + 1) * w + self.n] + self.setup.pit_loss)).collect()
    }

    pub fn compound_curve(&self, c: usize, lap: usize) -> Vec<f64> {
        let hi = self.limits[c].min(self.l - 1);
        (1..=hi).map(|life| self.grid(c).at(lap, life)).collect()
    }
}

fn distinct(seq: &[usize]) -> usize {
    let mut m = 0u8;
    for &c in seq {
        m |= 1 << c;
    }
    m.count_ones() as usize
}

/// itertools.product(items, repeat=r): last position varies fastest.
pub fn product(items: &[usize], r: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    for _ in 0..r {
        let mut next = Vec::with_capacity(out.len() * items.len());
        for p in &out {
            for &it in items {
                let mut q = p.clone();
                q.push(it);
                next.push(q);
            }
        }
        out = next;
    }
    out
}

fn distinct_permutations(v: &[usize]) -> Vec<Vec<usize>> {
    fn rec(rest: &mut Vec<usize>, cur: &mut Vec<usize>, out: &mut BTreeSet<Vec<usize>>) {
        if rest.is_empty() {
            out.insert(cur.clone());
            return;
        }
        for i in 0..rest.len() {
            let x = rest.remove(i);
            cur.push(x);
            rec(rest, cur, out);
            cur.pop();
            rest.insert(i, x);
        }
    }
    let mut out = BTreeSet::new();
    rec(&mut v.to_vec(), &mut vec![], &mut out);
    out.into_iter().collect()
}
