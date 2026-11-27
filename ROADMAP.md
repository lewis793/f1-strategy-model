# Roadmap

Model and product work still to do, roughly in priority order. Each item says why it
matters, what the approach is, and how we'd know it worked. Every model change should be
judged with the rolling evaluation (`python -m f1strat rolling`), not the single split.

## Done (2026-11)

- **Rolling-origin evaluation**: retrain before every test race (40 dry races since 2025),
  plus a model-independent check against real finishing positions (`f1strat/rolling.py`,
  `python -m f1strat rolling`). Result: drivers who ran the model's compound sequence gained
  +0.60 places (90% interval +0.22 … +0.99) vs those who didn't.
- **Per-race lap trend** (fuel burn + track evolution from the data) and **team-specific tyre
  wear**: implemented (`LapModel(terms=...)`, per-car corrections in the engine, team
  selector on the site), evaluated, and *not* made default: no gain beyond noise. Kept as
  options for later work, e.g. with a different penalty or combined with #3 below.
- **Why fuel and team-wear terms don't help (2026-11-27)**, from per-stint wear slopes in
  the 40 held-out races (`rolling.stint_slopes`, `run(fast=True)`):
  - *Team wear isn't predictable.* A team's wear deviation in one race correlates 0.02
    with its previous race and 0.06 with its season-to-date average. Even inside a race,
    a driver's later stints correlate −0.23 with their first. Penalties 50–800 all ≈ base.
  - *Fuel × wear is real but confounded.* Fuel-corrected stints lose ~0.03 s/lap early in
    the race and ~0.06 late; the base model predicts a flat ~0.04. A `fuel_wear` term (life
    × fuel left) captures it and cuts the systematic error by 10%, but its strategy picks
    lose 0.9–2.3 s more vs hindsight under *every* oracle, including its own. Its picks
    flip S-H into H-S: the slow early wear is mostly drivers managing pace in the opening
    stint, whatever the tyre. An all-compound version and a "when the stint started" term
    were no better. Kept as option `terms=("fuel_wear",)`, not default.
  - *Where the error actually is:* of the stint-slope variance, ~30% is race × compound
    (that weekend's tyre behaviour, unknown before the race), ~17% is measurement noise,
    and the rest is stint-to-stint and doesn't repeat. So the next gains in tyre modelling
    come from **information about this weekend** (practice, done below; #6 live updating),
    not more structure in the historical model. Lesson for scoring: compare variants
    against a common oracle (`evaluate` with another variant's oracle), not each
    variant's own.

- **Practice wear calibration (2026-11-27)**: `weekend.fit_practice_wear` adjusts each
  compound's wear rate from how lap times rise within practice long runs (one intercept
  per run: fuel loads unknown). Cuts race-level wear error ~10% (helps in 64% of races) and
  is the best variant on every rolling measure: time lost median 0.26 s vs 0.56 s, sim
  −0.52 vs −0.49 places; paired intervals still just include zero. On the site as a planner
  toggle (82 weekends). Not yet default: next step is more seasons of evidence, and a
  penalty that depends on how many laps practice gave per compound.
- **Common oracle in the rolling evaluation**: every variant is now scored against the
  base model + race correction, not its own.

## Next

### 1. Choose strategies by finishing position, not time
**Why:** the optimiser ranks by clean-air time; the race simulation only re-ranks its top
candidates, so it never *searches* for traffic-aware plans (undercut, staying out for track
position, covering the car behind).
**Approach:** in the Rust engine, evaluate the time-optimal candidates plus pit-lap
variants (±1–6 laps, as in the undercut data) by simulated finishing position for the
chosen car and grid slot; keep common random numbers so differences aren't noise.
**Done when:** rolling evaluation shows the position-based pick gains places vs the
time-based pick in the simulation *and* in the model-independent check.

### 2. Safety-car risk that varies through the race
**Why:** the hazard is constant after lap 1, only the first neutralisation is modelled,
and durations are fixed medians. Real risk clusters at the start, after pit windows
(cold tyres) and late in the race; races with one SC often get a second.
**Approach:** piecewise hazard by race phase (shrunk per circuit), duration distributions
per kind, a second-event scenario in the engine's re-planning.
**Done when:** the predicted distribution of first-event laps and counts matches held-out
races (calibration plot), and time lost doesn't get worse.

### 3. Uncertainty on every number
**Why:** "+0.6 s" and "P(best) 77%" look precise but the tyre model itself is uncertain.
**Approach:** refit on bootstrap resamples of races (each fit is ~3 s), re-run the
engine per resample, report intervals on expected Δ and P(best) in the planner.
**Done when:** intervals cover the hindsight-best outcome at the nominal rate in rolling
evaluation.

### 4. Out-lap / cold-tyre penalty
**Why:** the undercut data shows an out-lap effect the lap model ignores; it shifts the
value of stopping a lap earlier.
**Approach:** add an out-lap term per compound (pit-out laps are currently excluded from
training) and pass it to the engine as an extra cost on the first lap of each stint.
**Done when:** predicted undercut gains match the measured ones (median ~2 s, success by
laps stayed out).

### 5. Wet and mixed races
**Why:** wet laps are excluded; mixed races are where strategy matters most.
**Approach:** a crossover model (inters vs slicks lap-time difference vs track wetness,
from rainfall and lap-time data) and slick-to-inter decision rules in the engine.
**Done when:** the crossover lap is predicted within a couple of laps on held-out mixed
races.

### 6. Live races
**Why:** the engine is fast enough to re-plan every lap.
**Approach:** a small Python service ingests live timing (needs a paid OpenF1 key or F1's
own feed during sessions), updates each car's degradation from its own laps so far
(Bayesian update of the race-level terms), and pushes car state + grid to the browser,
which runs the same engine. The web app gets a Live page.
**Done when:** a replayed race fed lap by lap produces sensible plan changes at each
neutralisation, before trying it on a real session.

### 7. Product
- Planner: compare two cars/teams side by side; export a plan as a one-page brief.
- Replay: scrub through a race lap by lap with the plan updating as the race unfolds.
- Site build in CI: needs the data (~50 MB) somewhere CI can reach (release asset or
  object storage), then `python -m f1strat site` can run on push.
