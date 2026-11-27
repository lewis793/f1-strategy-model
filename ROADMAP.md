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

### 5. Make practice data useful
**Why:** sprint/practice laps made picks *worse* (README), most likely because practice
fuel loads are unknown.
**Approach:** estimate each long run's fuel from its own lap-time trend (same idea as the
per-race lap trend), down-weight practice vs race laps, drop runs that look like
qualifying simulations.
**Done when:** `--with-extra` stops hurting in the rolling evaluation.

### 6. Wet and mixed races
**Why:** wet laps are excluded; mixed races are where strategy matters most.
**Approach:** a crossover model (inters vs slicks lap-time difference vs track wetness,
from rainfall and lap-time data) and slick-to-inter decision rules in the engine.
**Done when:** the crossover lap is predicted within a couple of laps on held-out mixed
races.

### 7. Live races
**Why:** the engine is fast enough to re-plan every lap.
**Approach:** a small Python service ingests live timing (needs a paid OpenF1 key or F1's
own feed during sessions), updates each car's degradation from its own laps so far
(Bayesian update of the race-level terms), and pushes car state + grid to the browser,
which runs the same engine. The web app gets a Live page.
**Done when:** a replayed race fed lap by lap produces sensible plan changes at each
neutralisation, before trying it on a real session.

### 8. Product
- Planner: compare two cars/teams side by side; export a plan as a one-page brief.
- Replay: scrub through a race lap by lap with the plan updating as the race unfolds.
- Site build in CI: needs the data (~50 MB) somewhere CI can reach (release asset or
  object storage), then `python -m f1strat site` can run on push.
