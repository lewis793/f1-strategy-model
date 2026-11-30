# F1 Strategy Model

Predicts tyre behaviour (compound pace and degradation) from historical race laps,
knows each driver's remaining tyre sets and each circuit's safety-car risk, and ranks
pit strategies by expected race time. Comes with a technical web interface.

**Live site: https://lewis793.github.io/f1-strategy-model/** (static build of `web/`, deployed from the
`gh-pages` branch; see [Architecture](#architecture)).

`f1 strategy model.ipynb` is the original version (Ergast + OpenF1, XGBoost on lap
deltas), kept for reference; see [What changed](#what-changed-from-the-notebook).

## Quick start

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # (bin/python on macOS/Linux)
cd core/f1core-py && ../../.venv/Scripts/python -m maturin develop --release && cd ../..   # Rust engine (optional, 25x faster)

python -m f1strat fetch                 # OpenF1 races, sprints, practice, gaps 2023-2026 into cache/ (~1.5 h first time)
python -m f1strat build                 # -> artifacts/laps.parquet, pit_stops.parquet, extra_laps.parquet
python -m f1strat train                 # lap model + safety-car + overtaking models -> artifacts/
python -m f1strat insights              # team strategy scorecard + undercut table -> artifacts/
python -m f1strat evaluate              # held-out evaluation (last 16 races, ~35 s) -> artifacts/evaluation/
streamlit run app.py                    # local workbench, http://localhost:8501
python -m f1strat site                  # the website: data export + wasm engine + React app -> site/
python tests/parity_core.py             # Rust engine vs Python reference on every race
python -m pytest
```

After each session or race weekend, one command does all of the above that is needed:

```bash
python -m f1strat update                # fetch new sessions/races, rebuild, retrain if a race was added,
                                        # export (incl. the next race's practice, tyre sets, quali order),
                                        # build the site, run the tests, print a summary
python -m f1strat update --deploy       # ... and publish to GitHub Pages if the tests pass
```

OpenF1 locks unauthenticated access during live sessions; run it between sessions.

CLI:

```bash
python -m f1strat strategy Silverstone                         # typical front-runner tyre sets, SC risk on
python -m f1strat strategy Hungaroring --tyres back            # midfield sets (new softs left)
python -m f1strat strategy "Las Vegas" --tyres driver:VER      # sets reconstructed from that weekend
python -m f1strat strategy Monza --tyres "S=3,3 M=0,0 H=0" --sc-scale 1.5 --practice
python -m f1strat strategy Monza --no-sc --tyres unlimited     # old behaviour: green race, new tyres
```

```
Silverstone 2026: 52 laps, pit loss 25.2s, tyre-life caps {'SOFT': 33, 'MEDIUM': 34, 'HARD': 39}
tyres: S: 0 new + used [3, 3, 3, 6], M: 2 new + used [4], H: 2 new
neutralisation risk (x1): P(any)=80%  SC 62%  VSC 43%  red 6%  (from 4 races here)
strategy  stops pit_laps 1st-stop window  exp_gap  green_gap P(best)
     M-H      1     [33]           25-33    +0.0s      +0.6s     95%
  M-S(3)      1     [34]           30-34    +2.6s      +8.6s      0%
     H-M      1     [28]           20-30    +5.6s      +5.8s      0%
   M-H-H      2 [28, 40]           22-28    +5.9s     +18.8s      2%
```

`S(3)` = a soft set with 3 laps on it. `exp_gap` = expected time over safety-car
scenarios, `green_gap` = if the race stays green. Note how the two-stop goes from
+18.8 s (green) to +5.9 s (expected): it is the strategy that profits most from a
cheap stop under SC.

## Architecture

```
Python (f1strat/)                    Rust (core/f1core)                       Browser (web/)
data fetch · dataset · lap model  →  tyre-delta grid  →  optimiser · SC re-planning  ←  React + ECharts
training · evaluation · export       (per race)          race simulation               precomputed JSON
                                                          ├─ PyO3  → Python package     + engine in a Web Worker
                                                          └─ WASM  → website            (what-ifs in ~25–50 ms)
```

- **Python owns the model** (so it can keep evolving) and turns it into a *tyre grid* per race:
  lap-time cost for every compound × lap × tyre life. The model is linear in track
  temperature, so each race ships two grids (base + per-°C term) that reproduce any
  temperature exactly.
- **Rust owns the strategy maths** on that grid: exact pit-stop DP over compound
  sequences and tyre-set assignments, safety-car scenarios with re-planning, hindsight-best,
  replan, and the field simulation. One crate, two bindings: Python (`f1strat.core`;
  `Optimiser.optimise/hindsight_best/replan` delegate to it) and WebAssembly (the website).
- **Parity**: `tests/parity_core.py` runs all 91 races × 4 configurations through both the
  Rust engine and the pure-Python reference (`F1STRAT_PY_OPTIMISER=1`) and checks ranked
  plans, expected times, P(best), per-scenario times, hindsight and re-plans to 1e-6 s.
  Ties within 1e-9 s go to the earliest stop in both, so float noise never decides. Rust
  is ~25× faster (optimise with SC risk: ~25 ms native, ~25–50 ms in the browser).
- **Website** (`web/`, `python -m f1strat site`): static React + ECharts on GitHub Pages.
  Every default view is precomputed JSON (~10 kB per page, cached, prefetched on hover
  and when idle), so clicks are instant; anything custom (tyre sets, pit loss,
  temperature, SC risk, race simulation, another driver's replay) runs in the engine in a
  Web Worker. First load ≈ 0.4 s.
- **Live races (future)**: a small Python service ingests timing data and pushes car state
  + an updated grid; the browser runs the same engine on it.
  Built and evaluated so far (`f1strat/live.py`, `f1strat/live_position.py`): in-race tyre
  learning (small gain), re-planning from any lap (little over a plan that reacts to safety
  cars) and re-choosing by finishing position mid-race (no gain: −0.002 places per choice).
  See ROADMAP.md, Live races.

## Interface

The website (`python -m f1strat site`, published on GitHub Pages) and the local Streamlit
workbench (`streamlit run app.py`) show the same pages. The website's data is frozen at
build time and it has no practice calibration (that needs live OpenF1 access); the
workbench has both. Charts are [Apache ECharts](https://echarts.apache.org/) in both
(`web/src/charts/ec.ts`, `f1strat/echarts.py`, same style) and interactive in the chart
itself: crosshair tooltips, scroll/drag zoom and a
range slider on the lap axis (shift+scroll zooms y where enabled), box zoom / reset / data
table / PNG in the toolbox, click a legend entry to hide a series or use *all* / *inv* to
isolate one, hover a series to fade the others. Chart-specific settings sit in an
**Options** popover. Five pages:

- **Planner**: pick circuit/season, laps, pit loss, track temp, tyre sets (typical
  presets, a driver's reconstructed sets from that weekend, or edit the table), SC risk
  multiplier, practice calibration. Shows ranked strategies (expected vs green, pit
  window, P(best)), stint charts, *time vs the lap a safety car appears* per strategy,
  predicted lap times, race trace, one-stop pit-window curves, degradation curves and
  the neutralisation hazard by lap. **Race simulation** (toggle): the whole field
  simulated with track position, ranking your candidate strategies by finishing
  position from a chosen grid slot (P(win/podium/points), running position by lap).
- **Race replay**: any past race: every driver's actual stints (used sets hatched),
  SC/VSC/red windows, lap times, reconstructed race-start tyre sets, and the model's
  pick vs what the driver did vs the hindsight-best (in-sample, labelled as such), and
  where each would have finished in a simulation of the real field.
- **Evaluation**: the saved held-out results with per-race regret and the per-driver
  predicted-vs-actual scatter.
- **Insights**: team strategy scorecard (time lost to strategy relative to the field,
  per team / driver / race), undercut statistics (gain vs laps the target stayed out,
  gap before vs gain, by circuit), overtaking difficulty by circuit.
- **Model**: compound curves by season for a circuit, clean-lap counts, pit-loss
  distribution, neutralisation risk for every circuit.

## How it works

**Data** (`openf1.py`, `dataset.py`): OpenF1 laps, stints, pit stops, race control,
weather and drivers for every finished race 2023–2026 (91 races, ~102k laps), cached as
JSON and joined per session. Laps are flagged clean or given an exclusion reason (lap 1,
pit in/out, SC/VSC/red, wet, >107%), fuel-corrected (100 kg start fuel 2023–25, 70 kg
2026, 0.033 s/kg). Pit loss = `(in-lap + out-lap) − 2 × local clean pace`, green-flag stops.

**Gaps and running order** (`dataset.session_gaps`): OpenF1 `intervals` (gap to the car
ahead, ~4 Hz) and `position`, sampled at the end of every lap. 98% of clean laps have a
gap; 38% of them were within 1.5 s of the car ahead. Only the per-lap reduction is cached
(`cache/derived/`), since the raw intervals are ~3 MB per race.

**Pirelli compound numbers** (`data/compounds.csv`): the C-number behind "hard / medium /
soft" for all 91 races (C1–C6 in 2023–25, the new C1–C5 range in 2026), each row with
its source (Pirelli press releases, Formula1.com tyre previews). "Soft" is C3 at
Silverstone and C5 at Monaco. 2026 "Kuala Lumpur" is the Bahrain GP moved to Sepang.

**Lap model** (`model.py`): `fuel-corrected lap time = b[driver, race] + f(compound,
tyre life, race progress, track temp, circuit, season, gap ahead)`. `b` (pace on the day)
shifts all strategies equally. `f` is a hierarchical ridge regression: compound offset and
degradation at global → season → circuit → race level, each shrunk to the level above,
plus a tyre cliff, compound × race-progress and temperature terms, and:

- **compound-number terms** (offset and degradation per C-number, per tyre era), shared
  by every race that used that compound, so a circuit with little history borrows from
  every other race on the same rubber;
- a **dirty-air term** (time lost when < 1.5 s behind a car), so traffic isn't mistaken
  for tyre behaviour. Strategy predictions assume clean air.

Sprint races and practice long runs can also be used for training (`--with-extra`;
practice runs get their own intercept since fuel loads are unknown, so they only inform
degradation). They're off by default, because they made the held-out strategy picks
worse (see below).

**Tyre sets** (`tyres.py`): each driver's race-start inventory is rebuilt from the
stints of every session that weekend (FP, sprint, qualifying): a stint on age 0 is a
new set, a stint on age > 0 continues the matching used set, unseen sets of the
allocation are new. This explains 95% of the stints actually run in the 16 test races.
The optimiser uses one set per stint, starts a used set at its age, caps stint length
including those laps, and only allows sequences the sets exist for.

**Safety-car risk** (`safety.py`): SC/VSC/red-flag events parsed from race control
(start/end lap). Per circuit: lap-1 incident probability plus a per-lap hazard, both
shrunk towards the all-circuit average (~2.5 races of prior weight). The hazard is
**2.8× higher in the first 5% of the race after lap 1** (laps 2–4: start incidents, a
bunched field, cold tyres) than afterwards, a shape shared by all circuits. On held-out
2025–26 races this fits the observed neutralisations better (log-likelihood +0.09 per
race, interval +0.01 … +0.16); finer phases (pit windows, late race) were noise. Duration
= median (SC 4 laps, VSC 2). Pit cost under neutralisation is measured from stops made under it
vs cars that stayed out on the same laps: **58% of a green stop under SC, 79% under VSC**,
free under a red flag.

**Optimiser** (`strategy.py`): predicts a (compound × lap × tyre life) grid in one batch;
for every compound sequence (1–3 stops, ≥2 compounds, Monaco ≥2 stops from 2025, Pirelli's
per-set lap limits where set: Lusail 18 / 25 / 27 laps in 2023 / 2025 / 2026) and
assignment of sets, solves the optimal pit laps exactly by dynamic programming. With the
SC model, candidate plans (best per sequence plus first-stop variants ±8 laps) are
scored over ~100 scenarios (none, or SC/VSC/red starting on lap k, weighted by the
hazard). In each scenario the plan is followed until the event and the rest of the race
is **re-optimised** with the reduced pit cost, the sets left and the stops left, which is
what a pit wall does. The expected time therefore includes the value of keeping options
open. About 1 s per race.

**Overtaking** (`position.py`): every green lap on which a car starts within 1 s of the
car ahead is an overtaking chance (15k of them); it succeeded if the car is ahead by the end
of the lap. Logistic fit on the follower's pace advantage (race pace + tyre delta from the
lap model), the gap, and circuit/season terms shrunk to the average. +1 s/lap of pace
advantage multiplies the odds ×9; each 0.1 s of extra gap divides them by 1.6. Monaco is
hardest (4% at 0.5 s/lap and 0.6 s), Abu Dhabi and Barcelona easiest (~27%).

**Race simulation** (`racesim.py`): the whole field lap by lap, vectorised over a few
hundred Monte Carlo runs. Lap time = car pace + tyre delta + noise (0.43 s, the model's
residual) + pit loss. A car catching the one ahead passes with the overtaking model's
probability or is held up 0.3 s behind it, plus the dirty-air loss. Under SC/red flag the
field bunches up and stops are cheap; without given safety cars each run samples them
lap by lap from the SC model, so a race can have several (up to 3; simulated P(≥2) 24%
vs 29% in real races), and at each one cars pit if their stop was due within 10 laps. Check against the
real races (real strategies, pace on the day, gaps after lap 1, real safety cars): rank
correlation with the real result 0.92, ~1.7 places mean error, ~33 passes per race
(real: ~25). The simulation runs in the Rust engine (Python keeps a reference version).

**Undercuts** (`position.undercut_events`): 265 green-flag cases of a car pitting within
3.5 s of the car ahead, which pitted 1–6 laps later. Median gain 2 s; one lap later it
works 35% of the time, 3+ laps later ~65–80%. The tyre model predicts a median 1.35 s (1.5 s with the
optional fresh-tyre term: the first flying lap on a new set is 0.2–0.4 s quicker than the
tyre-life curve); the rest is likely selection (teams undercut a car that is struggling).

## How good is it

**Rolling-origin evaluation** (`python -m f1strat rolling`, ~20 min): before every dry race
since 2025 (40 races, 692 drivers), the model, SC model and overtaking model are retrained
on earlier races only, then every finisher gets a pick for their own tyre sets. Every
variant is scored against the *same* oracle (the base model corrected to the race's own
laps); scoring each against an oracle built from itself flatters whatever it believes.
Picks are timed as a pit wall drives them: re-planning at each neutralisation in turn,
knowing only that one (until 2026-11-28 the re-plan saw every neutralisation of the race,
which made time lost look ~0.4 s better than it is).

| model | lap error | time lost, median | ≤ 5 s | sim Δ places | followed the model: places gained (90% interval) |
|---|---|---|---|---|---|
| base (default) | 0.521 s | 0.92 s | 75% | −0.45 | **+0.61** (+0.24 … +1.00) |
| **+ practice wear calibration** | **0.515 s** | **0.50 s** | **77%** | **−0.47** | +0.60 (+0.21 … +1.01) |
| + team tyre wear | 0.522 s | 1.51 s | 72% | −0.38 | +0.64 (+0.30 … +0.98) |
| + per-race lap trend | 0.523 s | 1.07 s | 70% | −0.40 | +0.53 (+0.14 … +0.94) |
| + fuel × wear | 0.519 s | 1.82 s | 68% | −0.34 | +0.52 (+0.11 … +0.93) |

The last column is the check that can't flatter the model: drivers whose real compound
sequence matched the model's pick gained **0.6 places more** (lap 1 → finish, vs drivers
who started in the same place) than those who didn't, and the interval excludes zero. It
is observational (teams choose strategies for reasons the model doesn't see), but it is
real-world evidence that the picks are good. Matching only the *start* compound shows no
such effect, so it's the whole plan that matters.

**Practice calibration** (`weekend.fit_practice_wear`; `strategy --practice`, the planner's
practice toggle) is the only change that improves every measure: paired with base it saves
0.48 s (90% interval −1.27 … +0.37) and gains 0.02 simulated places (−0.06 … +0.01) —
consistent, but not yet beyond noise. It uses only how lap times *rise* within each
practice long run (one intercept per run, since practice fuel loads are unknown) to adjust
each compound's wear rate for that weekend. The earlier version also took compound
offsets from practice and made picks worse: low-fuel soft runs looked like soft pace.

The history-only terms don't help, and with a common oracle fuel × wear and the per-race
lap trend are clearly worse. Why, from per-stint wear slopes ([ROADMAP.md](ROADMAP.md)):
team wear deviations don't repeat from race to race (correlation 0.02); fuel × wear is
real (stints lose ~0.03 s/lap early, ~0.06 late) but is mostly drivers managing pace in
the opening stint, so the term credits it to the tyre and flips S-H into H-S. About 30%
of wear error is the weekend's own behaviour — information practice (and, later, live
laps) can supply and history can't.

**Choosing by finishing position** (`f1strat/chooser.py`, `python -m f1strat.chooser_eval`):
re-ranking the best plans by simulated finishing position (traffic, overtaking, SC risk)
does not beat the time-based pick *before* the race (+0.02 places per driver, interval
−0.03 … +0.07). Given the real field, race pace and tyre behaviour it gains 0.16 places
(−0.22 … −0.09), so it is kept as the building block for live re-planning
([ROADMAP.md](ROADMAP.md)).

**How sure is the planner?** (`f1strat/uncertainty.py`; the planner's *Model uncertainty*
toggle). The tyre model is refitted on 20 race-resampled bootstraps; each refit becomes a
per-compound correction (offset, wear rate, race progress) to the main model, which the
engine re-plans with. Calibration on 200 held-out cases (top-5 finishers, 40 races): when
the planner was ≥ 80% sure of its pick using safety-car scenarios alone, the pick was the
hindsight-best sequence only 66% of the time, and 21% of the time the actual best had
been given 0%. Averaging over the refits: ≥ 80% sure → right 78% of the time, 0% given to
the actual best in 1% of cases; log score +0.26 per case (+0.06 … +0.46). The typical 90%
range on the pick's time gap is ~1.4 s.

| stated P(pick best) | SC only: cases, hit rate | incl. model uncertainty: cases, hit rate |
|---|---|---|
| < 40% | 5, 60% | 40, 35% |
| 40–60% | 7, 0% | 57, 53% |
| 60–80% | 26, 42% | 31, 68% |
| ≥ 80% | 162, 66% | 72, 78% |

**Wet and mixed races** (`f1strat/wet.py`, Insights → *Wet races*): wet laps are not used
by the dry tyre model. For the 8 races since 2023 with real intermediate running, the tab
shows pace on each tyre type vs dry pace, who switched when and what it gained. Teams
switch as a herd, so only ~48 laps have both tyre types on track, and no simple crossover
rule generalises yet (best: "follow the crowd", 61% held out). `python -m f1strat.history`
adds 2018–2022 wet races from F1's timing archive (locked during race weekends).

**Single split** (`python -m f1strat evaluate`): trained on the 75 races before the test
window, tested on the 16 most recent (2026 Monaco → Kuala Lumpur).

**Tyre-set reconstruction**: 95% of the 1,015 race stints are explained by a set in the
reconstructed inventory (right compound, age ±1 lap).

**Which data helps** (each new source alone, then combined; same 16 test races):

| training setup | median lost | mean lost | races ≤ 5 s | soft−medium gap err | real-driver corr |
|---|---|---|---|---|---|
| races only (before) | 4.2 s | 8.4 s | 9/16 | 0.22 s | 0.24 |
| + gaps (dirty air) | 3.9 s | 8.0 s | 8/16 | 0.24 s | 0.10 |
| + compound numbers | 0.7 s | 7.4 s | 10/16 | 0.20 s | 0.32 |
| + sprints & practice | 8.4 s | 10.5 s | 7/16 | 0.23 s | 0.31 |
| all three | 4.9 s | 9.0 s | 8/16 | 0.26 s | 0.08 |
| **compound numbers + gaps (default)** | **0.7 s** | **7.1 s** | **11/16** | 0.23 s | 0.13 |

("lost" = the tyre sets + SC chooser, measured as in 2. below.) Compound numbers are the
clear win. Gaps improve lap-level accuracy and, on top of compound numbers, regret.
Sprints and practice hurt, so they are opt-in. The likely causes are unknown practice
fuel loads, practice tyre behaviour differing from races, and sprint fuel being a guess.

**1. Does the tyre model explain real drivers' race times?** Each driver's summed
green-lap time, minus their qualifying gap × laps, compared with the strategy cost the
model predicts for the laps they actually ran. This test is independent of the model's
own assumptions but noisy: qualifying pace is a weak proxy for race pace, with a residual
std of 20–40 s per race against 5–20 s of predicted strategy differences. The median
per-race correlation moves between 0.1 and 0.3 across setups, and "count stops × pit
loss" alone scores 0.21, so this test can't confirm or reject the tyre model.

**2. Regret in the realised race**: each chooser picks before the race for the winner's
tyre sets. The pick is raced through the race's own tyre behaviour and the safety cars
that actually happened, re-planning at the first one. It is then compared with the best
strategy in hindsight. Default setup:

| chooser | median | mean | races ≤ 5 s |
|---|---|---|---|
| old (new tyres, green only) | 1.8 s | 8.2 s | 9/16 |
| + tyre sets | 1.8 s | 7.6 s | 10/16 |
| **+ tyre sets + SC risk** | **0.7 s** | **7.1 s** | **11/16** |
| + tyre sets + SC + practice | 2.3 s | 6.1 s | 10/14 |
| naive "M→H at 40%" | 5.7 s | 9.8 s | 8/16 |
| what the winner actually did | 14.1 s | 13.8 s | 5/14 |

The last row is the important caveat. Scored this way, winners lose 14 s, which is not
believable. The yardstick shares the model's view of the tyres (and ignores track
position and traffic), so this measures consistency with the model as much as quality.

**2b. Positions in a simulated race** (track position; fixes the caveat above). The real
field of each test race is simulated (real strategies, pace on the day, gaps after lap
1, real safety cars, overtaking model fitted on training races). For each of the top 5
finishers the strategy is swapped for each chooser's pick and the change in finishing
position is measured (120 runs, common random numbers):

| chooser | mean Δ position | median | gains ≥ ½ place | loses ≥ ½ place | mean Δ time |
|---|---|---|---|---|---|
| time-optimal with hindsight | −0.79 | −0.43 | 49% | 4% | −11.5 s |
| **model pick (+tyre sets +SC)** | **−0.52** | **−0.09** | **40%** | **10%** | −7.2 s |
| naive "M→H at 40%" | −0.39 | −0.02 | 30% | 13% | −3.1 s |

(70 driver-races: top 5 of each of the 16 test races, minus wet/short fields.) With track
position the "real strategies are 14 s off" result shrinks to about half a place, and the
model's pick beats the naive plan on every measure. It still says top-5 drivers would on
average have gained places with the model's pick, which is partly the shared tyre model:
the simulation uses the same (race-corrected) tyre behaviour the picks were optimised on.

**3. Agreement with the winner**: same compound sequence 1/16, same number of stops
5/16, same start compound 6/16 (up from 3/16 before compound numbers and gaps).

**The soft bias**: in the raw 2026 laps (relative to the field on the same lap and to the
driver's own race pace), softs degrade about as slowly as mediums and hards and are
slightly quicker, unlike 2024. So the model's liking for softs comes from the data. What
makes teams start on mediums is likely outside it: track position, the start, traffic, or
the cost of being on the "wrong" tyre when others pit. A track-position model using the
new gap data is the obvious next step.

Other caveats: Madring (new circuit) and Monaco remain the worst misses.

## What changed from the notebook

1. **Compound data was joined on (year, driver, lap number) without the race**, so every
   lap picked up compounds from that lap number in *every* race of the season (963k
   "laps" for 2023–24 instead of ~50k). Compound labels were mostly noise.
2. **The target subtracted a per-circuit-per-compound median**, deleting the pace gap
   between compounds, the main thing strategy depends on.
3. Train/val/test masks compared index labels after a sort; CV was random on
   time-ordered, duplicated data.
4. Fuel burn ran out at lap 37 (3 kg/lap from 110 kg).
5. The simulator set every team feature to 0, couldn't match circuit names to pit times,
   ignored race length and compared four hand-written strategies.
6. Ergast is shut down; FastF1 now needs an F1 TV login, so data comes from OpenF1.

## Ideas / next steps

- Choose strategies *by* simulated finishing position inside the optimiser (now the
  simulation only re-ranks the time-optimal candidates).
- Car-specific tyre wear (per-team degradation terms, shrunk to the average).
- Error bars from refitting on resampled races.
- Make sprint/practice data help: estimate practice fuel loads, weight them down.
- A better race-pace estimate for the real-driver check (e.g. long-run practice pace).
- Better practice extraction: estimate fuel load per run, use sprint races as data.
- FastF1 (`python -m fastf1 auth f1tv --authenticate` with an F1 TV account) for
  per-lap track status and car telemetry.
