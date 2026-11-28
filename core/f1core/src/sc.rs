//! Safety-car / VSC / red-flag risk for one circuit (port of `SCModel.lap_hazard` and
//! `SCModel.scenarios`). Parameters come from the fitted Python model.

use crate::optimiser::Scenario;
use serde::Deserialize;

pub const KINDS: [&str; 3] = ["SC", "VSC", "RED"];

#[derive(Clone, Debug, Deserialize)]
pub struct ScParams {
    /// per-lap hazard from lap 2 on, per kind
    pub hazard: [f64; 3],
    /// probability of an event starting on lap 1, per kind
    pub start: [f64; 3],
    pub duration: [usize; 3],
    pub pit_factor: [f64; 3],
    /// race-phase shape of the hazard after lap 1: upper edges of progress (lap-1)/n and a
    /// multiplier per bin (empty = constant hazard)
    #[serde(default)]
    pub phase_edges: Vec<f64>,
    #[serde(default)]
    pub phase_mult: Vec<f64>,
}

impl ScParams {
    /// kind -> h[0..=n] (index 0 unused): P(event of kind starts on lap | none yet).
    pub fn lap_hazard(&self, n: usize, scale: f64) -> [Vec<f64>; 3] {
        let mut out: [Vec<f64>; 3] = Default::default();
        for k in 0..3 {
            let mut h = vec![0.0; n + 1];
            if n >= 1 {
                h[1] = self.start[k];
            }
            for j in 2..=n {
                h[j] = self.hazard[k] * self.phase_at(j, n);
            }
            out[k] = h.iter().map(|x| (x * scale).clamp(0.0, 0.5)).collect();
        }
        out
    }

    /// Multiplier of the hazard on lap j (same binning as Python's `phase_index`).
    pub fn phase_at(&self, j: usize, n: usize) -> f64 {
        let m = self.phase_mult.len().min(self.phase_edges.len());
        if m == 0 {
            return 1.0;
        }
        let p = (j as f64 - 1.0) / n as f64;
        let i = self.phase_edges[..m].iter().position(|&e| p < e).unwrap_or(m - 1);
        self.phase_mult[i]
    }

    /// P(first event of each kind starts on lap j), j = 1..=n.
    pub fn first_event(&self, n: usize, scale: f64) -> [Vec<f64>; 3] {
        let hz = self.lap_hazard(n, scale);
        let surv = survival(&hz, n);
        let mut out: [Vec<f64>; 3] = Default::default();
        for k in 0..3 {
            out[k] = (1..=n).map(|j| hz[k][j] * surv[j - 1]).collect();
        }
        out
    }

    pub fn p_any(&self, n: usize, scale: f64) -> f64 {
        let hz = self.lap_hazard(n, scale);
        let mut p = 1.0;
        for j in 1..=n {
            p *= 1.0 - (hz[0][j] + hz[1][j] + hz[2][j]);
        }
        1.0 - p
    }

    /// First-neutralisation scenarios (GREEN first), laps grouped in `bucket`-lap bins.
    pub fn scenarios(&self, n: usize, bucket: usize, scale: f64) -> Vec<Scenario> {
        let hz = self.lap_hazard(n, scale);
        let surv = survival(&hz, n);
        let mut out = vec![];
        for k in 0..3 {
            let mut b0 = 1;
            while b0 < n {
                let hi = (b0 + bucket).min(n);
                let mut w = 0.0;
                for j in b0..hi {
                    w += hz[k][j] * surv[j - 1];
                }
                if w > 1e-6 {
                    let d = self.duration[k];
                    out.push(Scenario { kind: k + 1, start: b0, end: (b0 + d - 1).min(n), pit_factor: self.pit_factor[k], weight: w });
                }
                b0 += bucket;
            }
        }
        let none = 1.0 - out.iter().map(|s| s.weight).sum::<f64>();
        let mut all = vec![Scenario { kind: 0, start: 0, end: 0, pit_factor: 1.0, weight: none }];
        all.extend(out);
        all
    }
}

/// surv[j] = P(no event in laps 1..=j)
fn survival(hz: &[Vec<f64>; 3], n: usize) -> Vec<f64> {
    let mut surv = vec![1.0; n + 1];
    for j in 1..=n {
        surv[j] = surv[j - 1] * (1.0 - (hz[0][j] + hz[1][j] + hz[2][j]));
    }
    surv
}
