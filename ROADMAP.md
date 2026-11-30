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
  options for later work, e.g. with a different penalty.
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
    come from **information about this weekend** (practice, done below; #2 live updating),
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
- **Choosing by finishing position (2026-11-27)**: `f1strat/chooser.py` re-ranks the
  optimiser's best plans (sequences + pit-lap variants) by simulating the whole field with
  common random numbers; `python -m f1strat.chooser_eval --mode ...` scores it against the
  time pick in a simulation of the *real* field, 40 races / 679 drivers (Δ places per
  driver, negative = better):

  | what the chooser knows | picks changed | Δ places (90% interval) |
  |---|---|---|
  | pre-race (grid, quali pace, rivals on their best plans) | 60% | +0.02 (−0.03 … +0.07) |
  | … with rival plans / pit laps / pace made uncertain | 62% | +0.07 (+0.01 … +0.13) |
  | + rivals' actual strategies | 27% | +0.01 (−0.03 … +0.05) |
  | + actual race pace | 56% | +0.02 (−0.02 … +0.07) |
  | + the race's actual tyre behaviour | 71% | −0.06 (−0.13 … −0.00) |
  | everything (upper bound) | 55% | **−0.16 (−0.22 … −0.09)** |

  Pre-race it doesn't beat the time pick: its predicted gains (+0.4 places) don't predict
  real ones (correlation −0.1); mostly it undercuts rivals by 2–4 laps, which only works
  against rivals whose stops it knows. With full information it does gain places, and its
  predictions become informative (correlation +0.4). So it's a **live-race tool** (#2):
  re-choose by position once rivals' stops, pace and this race's tyre wear are observed.
  Not used in the planner's recommendation; the planner's race simulation already lets you
  compare plans by position for a field you set up.
- **Safety-car risk through the race (2026-11-27)**: the hazard after lap 1 now has a
  race-phase shape (`safety.phase_shape`): 2.8× in the first 5% of the race, 0.92×
  after. Held-out 2025–26 races: log-likelihood +0.09 per race (+0.01 … +0.16); a 7-bin
  shape looked better in-sample but was noise on held-out races. The race simulation now
  samples several neutralisations per race (P(≥2) 24% vs 29% real) and cars react to each.
  Strategy picks barely change (0.7% of sequences; −0.07 s time lost, not significant):
  nobody pits on laps 2–4. Not done: second events in the optimiser's expected time.
  Raising the hazard ×1.4 (a stand-in for the extra late-race exposure) changed 22% of
  picks and made them worse (+0.26 s; worse in 13% of cases, better in 2%), so it's
  unlikely to help. Real races cluster more than independent events predict, but that
  comes from a few chaotic, mostly wet races, which the dry model doesn't cover (#1).
- **Out-lap / fresh tyres (2026-11-27)**: there is no extra cold-tyre cost to model. Pit
  loss is measured as in-lap + out-lap − 2 × local pace, so the out-lap is already in it,
  and its median is the same whichever compound is fitted, new or used (±0.03 s). The
  opposite effect exists: the first flying lap on a new set is 0.21 s quicker (hard,
  medium) / 0.44 s (soft) than the smooth tyre-life curve (`terms=("fresh",)`). The model
  under-predicted the 249 measured undercuts by +0.45 s (median); with the term +0.30 s
  (success 46% predicted vs 51% real; part of the rest is probably selection: teams
  undercut when they see the car ahead struggling). Strategy: 3.8% of picks change, time
  lost +0.10 s vs base (−0.05 … +0.30) under the base oracle and +0.08 s under its own:
  no gain, so it stays an option, not default.
- **Model uncertainty (2026-11-27)**: `f1strat/uncertainty.py` refits the tyre model on 20
  race-resampled bootstraps and turns each into a per-compound correction (offset, wear
  rate, race progress; new `prog` term in the engine's correction). Engine op
  `uncertainty` re-plans per refit; the planner's *Model uncertainty* toggle shows a 90%
  range of each strategy's gap and P(best) including model uncertainty. Calibration on
  held-out 2025–26 races: SC-only P(best) said ~91% and was right 66% of the time (0% given
  to the actual best in 21% of cases); with refits ~88% → 78% (0% in 1%); log score +0.26
  (+0.06 … +0.46). Still a bit overconfident at the top (the race's own tyre behaviour
  varies more than the bootstrap captures); a next step would be adding race-level
  variation (the spread of race × compound terms) to the replicates.

## Next

### 1. Wet and mixed races
**Why:** wet laps are excluded; mixed races are where strategy matters most.
**Tried (2026-11-27), not usable yet:** only 8 races have real intermediate running
(4,756 inter laps, 84 full-wet), and teams switch as a herd, so laps with both slicks and
inters on track number ~48 across 7 races (0–8 per transition, except Melbourne 2025).
The crossover moves 3–5 s per lap (Zandvoort 2023: slicks 22 s slower → 5 s faster in
seven laps). A crossover rule on lap-time inflation vs dry pace ("slicks once within X%")
does not generalise: leave-one-race-out it picks the faster tyre on 37% of overlap laps
(slick inflation) / 11% (inter inflation), with the fitted threshold jumping 5–18%;
"follow the first car proven faster" could be measured in only 3 green transitions. The
dry-pace reference is itself uncertain (other seasons' laps when the race was wet).
Of the simple rules, "follow the crowd" (share of the field already on inters) does best
(61% held out) but is still weak evidence on 7 races.
**In progress:** `f1strat/history.py` fetches 2018–2022 races from F1's timing archive
(FastF1) and keeps those with wet running, in the same schema (`wet_laps.parquet`, plus
dry-pace references per circuit/season). F1 answers 401 for the archive during race
weekends (also outside sessions; seen on the 2026 Qatar weekend), so run
`python -m f1strat.history` after the weekend (1–2 h: FastF1 allows 500 calls/h). Then
rerun `python -m f1strat.wet` (rule tests) and `python -m f1strat web --only wet`.
**Built:** the *Wet races* tab on Insights (`f1strat/wet.py`, `wet.json`): per race, pace
on each tyre type vs dry pace, share of the field on inters, safety-car laps, every
driver's switch with time gained, and the held-out rule tests.
**Still needed for a model:** the older races; a track-wetness signal (rainfall
intensity, track temperature drop) rather than lap-time inflation alone; for live use the
direct comparison of cars already on the other tyre. Pre-race prediction needs a forecast.
### 2. Live races
**Step 1 done (2026-11-28): in-race tyre learning** (`f1strat/live.py`). Replaying 43 races
at 20–80% distance: practice calibration + a strongly shrunk in-race correction (penalty
300) improves rest-of-race lap error by 0.010 / 0.015 s at 50 / 65% and wear-rate error by
0.003–0.005 s/lap (intervals exclude zero); weak shrinkage hurts. Small (2–3%), so live
value must come mostly from race state.
**Step 2 done (2026-11-28): live re-planning + closed-loop replay.** Engine op `live`
(`Optimiser.live_options`) re-plans from any lap given the car's state and ranks the
remainders by expected time over safety cars still to come. `live.evaluate_replay` drives
the top-5 finishers of 40 races lap by lap. Time lost vs hindsight (median / mean):
pre-race plan reacting to each neutralisation 1.24 / 4.49 s; live every lap 1.87 / 4.56;
live + in-race tyre learning 1.90 / 4.28 (vs reacting −0.21 s, −0.79 … +0.32; in races
with neutralisations −0.24 s, −0.55 … +0.04). On time alone, live re-planning adds little
over a good plan that reacts to safety cars.
**Found on the way:** every "re-plan at the first neutralisation" yardstick knew all of the
race's neutralisations (hindsight). Fixed everywhere (`evaluate.react_plan`, the engine's
replay op, the rolling evaluation, the site's Replay page); rolling numbers re-run.
**Step 3 done (2026-11-30): in-race position chooser** (`f1strat/live_position.py`). The
field simulator (Rust + Python) can now start from the end of any lap with the real gaps
(check: from half distance with the real rest of the race, rank correlation with the result
0.90 vs 0.83 for the order at that lap). At 25/45/65% distance each car re-chooses by
simulated finishing position using only laps already run: real gaps, rivals' stints so far
and their own best remainders (jittered), pace shown so far, in-race tyre learning. Scored
in the real rest of the race (40 races, 1,970 choices): Δ −0.002 places per choice
(−0.014 … +0.009); changes 5% of choices; when it does, −0.05 places for +2.1 s, while it
predicted 0.44 places. With rivals' plans taken as known (partial, 21 races): −0.005.
**Conclusion:** the full-information gain (−0.16) comes from rivals' future stops and pace,
not from anything the race so far reveals. Live tool: time-optimal re-planning that reacts to
safety cars (step 2) with the position simulation shown as information, not as the pick.
**Next:** the Live page (below) when a live timing source is available.
**Why:** the engine is fast enough to re-plan every lap.
**Approach:** a small Python service ingests live timing (needs a paid OpenF1 key or F1's
own feed during sessions), updates each car's degradation from its own laps so far
(Bayesian update of the race-level terms), and pushes car state + grid to the browser,
which runs the same engine. The web app gets a Live page.
Each lap, re-choose by finishing position (`f1strat.chooser`) with the observed field:
rivals' stops so far, their pace, and this race's tyre wear; that is the information the
position chooser needs to beat the time pick (see Done).
**Done when:** a replayed race fed lap by lap produces sensible plan changes at each
neutralisation, and the in-race position chooser gains places over the time pick in
`chooser_eval` with information limited to laps already run.

### 3. Product
- Planner: compare two cars/teams side by side; export a plan as a one-page brief.
- Replay: scrub through a race lap by lap with the plan updating as the race unfolds.
- Site build in CI: needs the data (~50 MB) somewhere CI can reach (release asset or
  object storage), then `python -m f1strat site` can run on push.
