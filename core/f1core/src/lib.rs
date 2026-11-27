//! f1core: the strategy engine shared by the Python package (PyO3) and the website (WASM).
//!
//! It works on a *tyre-delta grid* (lap-time cost per compound × race lap × tyre life),
//! which the Python lap model produces. The model itself stays in Python, so it can keep
//! evolving; this crate only does the strategy maths on top of it:
//!
//! * `optimiser` — exact pit-stop DP over compound sequences and tyre-set assignments,
//!   safety-car scenarios with re-planning, hindsight-best, replan.
//! * `sc` — safety-car / VSC / red-flag hazard and scenarios.
//! * `sim` — Monte Carlo race simulation of the whole field with track position.
//! * `api` — JSON in / JSON out, used by both bindings.

pub mod api;
pub mod optimiser;
pub mod sc;
pub mod sim;

pub use api::call;
