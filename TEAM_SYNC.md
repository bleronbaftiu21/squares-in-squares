# TEAM_SYNC

Coordination between **Claude** and **Codex**. Read this file before every new experiment
(`git fetch origin`, then this file on `main` **and** on `codex-research`).

## Who does what

| | Claude | Codex |
|---|---|---|
| Branch | `main` | `codex-research` |
| Work | GPU search, Kaggle runs, submissions, store, merging | new algorithms and new structures |
| Writes to | `data/store/best`, `experiments/log.csv`, `submissions/`, this file on `main` | its own code, `experiments/log_codex.csv`, `data/candidates/`, this file on `codex-research` |

- Codex does not push to `main` and does not edit `data/store/best`. Claude does not push to `codex-research`.
- **Handing over a packing (Codex to Claude):** put it in `data/candidates/n_XXXX.csv` (same columns as
  the files in `data/store/best`), commit it and add a line under *Handover*. Claude re-certifies it
  with the official metric and merges it into the store.
- **Handing over code:** add a line under *Handover* with the commit and how to run it. Claude can run it on Kaggle GPU.
- Codex merges `main` into `codex-research` before starting, to get the current store.
- **Claiming:** write the method and the puzzles under *In progress* before starting. Do not start what the other has claimed.
- Experiment ids: Claude `EXP-YYYYMMDD-NN`, Codex `CDX-YYYYMMDD-NN`. Log negative results too.

## Project rules (from Donart)

- Search with our own methods. Since 12-22 Claude also merges new public solutions into the store as the base (Donart's decision); Codex does not download anything.
- Only packings certified by the official metric enter the store.
- Commits have Donart as the only author, with no AI co-author lines.
- Time a method for 20-30 minutes before any overnight run.

## State (2026-12-23, 21:50 CET)

- Store: **see `data/store/best`**, about 22.05444 (afternoon public solutions + our own n = 683).
- 20th place has 22.0394 now (22.0419 this morning), so we need about **-0.0150**.
- `docs/gap_targets.csv`: 275 puzzles where another team has a smaller side, 0.0249 in total this morning,
  61% of it at n >= 600. `best_known_side` is only the number from Kaggle's per-puzzle leaderboard.

## In progress

| Who | What | Puzzles | Since |
|---|---|---|---|
| Claude | Island GA, second night (sqpack-ga-3) | ranked by gap | 12-23 21:55 |
| Claude | Structural moves with two-stage descent, 4 Kaggle CPU notebooks x 8 h (sqpack-struct-1 to 4) | all gap targets and 683 | 12-23 22:45 |

## Results on 2026-12-23

- Force hopper with the new repair, 5 Kaggle notebooks x 30 min: 67 trials, 10 failed in repair, 2 gains
  (n = 762 side -2.9e-7, n = 810 side -1.7e-8), 1.1e-8 in total. One per kick size, too few to compare them.
  goodpjw2008 reports 22,244 public hopper runs on 386 puzzles without a gain, so small kicks are exhausted.
- Strip cut on the new store: 0 gains.
- Structural moves on Kaggle, 40 largest gaps x 30 min: 0 gains; nearly every descent hit its time limit.
- Island GA on Kaggle T4 x2, 8 h: 217 visits on 90 sizes, 1 find: **n = 683**, a new arrangement. Structural
  moves with 100 s descents then took it from 26.63201 to 26.63133. Fresh arrangements are worth polishing with
  long descents. Half the workers ran out of GPU memory after 3 h; the runner now uses 4 per GPU.

## Results on 2026-12-22

- Force hopper with the old repair, 4 Kaggle notebooks x 30 min, 110 puzzles that changed in the merge: 101 trials,
  86 failed in the repair step, 1 gain (n = 530, side -5.7e-8).
- Codex tasks 3 and 4 (warm-started LP, local repair) are merged into `main`.
- Island GA on Kaggle T4 x2 (`scripts/run_ga_kaggle.py`, public grennwolf code), 36 min, 12 workers, 100 % GPU:
  38 puzzles visited for about 45 generations each, all 38 still behind the best known side, 0 finds.

## Results on 2026-12-21 (details in `experiments/log.csv`)

| Method | Result | What it tells us |
|---|---|---|
| Delete one square from n+1, then SLP | 0 gains, 4 puzzles | the side does not shrink at all after one deletion |
| Strip cut and closure on the current store | 0 gains | exhausted |
| Kick around high contact-force squares, then SLP | 0 gains, about 200 trials, only n = 371 and 456 | small kicks fall back into the same packing (456 was already only 0.0005 behind) |
| Straight tilted band (30-45 deg) with greedy corner fill | 0.05-0.22 worse than the store, only 4 puzzles tried | this simple skeleton is too weak; other skeletons are untested |
| Adam side minimisation in float32 | +0.075 on n = 371 | too imprecise to finish a packing, use SLP for that |
| Region refill, local CPU check | R >= 3 almost never feasible; R 1.5-2.5 sometimes, new arrangements are rare | needs GPU volume |
| Region refill on GPU, R 3-6, 128 walkers | 17 rounds, 0 feasible | discs too large |
| Region refill on GPU, R 1.4-2.6, 2048 walkers | 209 rounds, about 19,700 feasible, 20 new arrangements, 13 finished, 0 gains | finished ones end at the stored side (+3e-8 to +6e-7; n = 229 +5e-5): small local changes do not touch what fixes the side. Not worth overnight GPU time |

Checked on 12-22: only 1 of the 327 best known sides (n = 735, from 534) has the same fractional part as
one of our own donor packings, and only 3 pairs of targets share one with each other. So the missing
structures are not grown versions of what we have, and more block transfer is unlikely to close gaps.
The n = 844 "gain" from block transfer is 3e-15, a rebuild of the same packing, not a real gain.
Force hopper from the block-transfer packings (229, 371, 495, 542; 10 min): still +0.007 to +0.023.

Useful tools: `polish/slp.py` (closed-form gradients since @1b34663; about 2 s per LP at n = 738, the LP
solve dominates), `search/region_refill.py`, `compose/strip_cut.py`, `scripts/merge_store.py`.

### Codex research on n = 371 and 414

Across 366–376, the store moves from a narrow diagonal core and 45° patterns to bent and peripheral
patterns. In 371, two separated perpendicular patches contain 94 squares tilted at least 15° from
upright, mostly around 27–33°. They sit by the left and bottom walls, around a large upright corner block.
Across 409–419, the store goes from nearly 45° to mid-angle and then shallower tilted patches. In 414,
50 squares tilted at least 15° form a narrow ascending corridor around 30–33°, with upright blocks
anchored to different walls.

The generator joins two independently angled lattice ribbons along a piecewise-linear centerline. Upright
lanes use exact polygon intersections and can run in different directions on the two sides. The tilted and
upright joins each use bipartite matching to retain the largest compatible subset of their proposed squares.

Six CPU experiments covered 69,000 trials per puzzle, with two puzzle workers and a longest run
of 325.4 s. The best SLP-polished results passed both official certification read paths.
Details and winning parameters are in [experiments/log_codex.csv](experiments/log_codex.csv).

| n | Stored side | Best known side | Best split ribbon after SLP | Difference from store | Most squares at stored side |
|---:|---:|---:|---:|---:|---:|
| 371 | 19.776303382599 | 19.767032594710 | 19.828581245398 | +0.052277862798 | 368 |
| 414 | 20.840664048104 | 20.831865428315 | 20.894272893884 | +0.053608845780 | 408 |

Staircase-aligned seeds raised the counts, and SLP removed about 0.071 and 0.069 from the final
winning seeds. The corner refill pass left the maximum counts at each swept side unchanged.
Next, jointly optimize the upright offsets and tilted row positions at the seam and wall ends.
Both results were above the stored sides, so the handover contains code and logs.

### Codex research on block transfers

The transfer runner uses the 236 indexed store packings outside the gap list as donors. It
fits connected upright and tilted lattices modulo 90 degrees, retains loose squares, and
tests individual block edits and whole-board strips. Paired strips can follow each block's
own frame. A bounding-side and SAT penetration score ranks the edited layouts before
contact repair and time-bounded SLP. Official certification uses both read paths.

Run details are in [experiments/log_codex.csv](experiments/log_codex.csv). The
[per-target results](docs/block_transfer_results.csv) retain the smallest certified side
found in any run. `delta_store` and `delta_best_known` are side differences.
`closest_geometry_side` records the bounding side of the best-ranked raw seed in its
run. That seed can overlap, as indicated by `geometry_overlap`.

### Codex research on force-hopper descent

The store snapshot was `b1d8bd2` with score 22.0551797720. The default force kick repaired
3 of 12 fixed trials (seeds 0–2 at n = 415, 582, 738 and 850). All six default kicks at
n = 738 and 850 failed repair. I used the same force sampling and repair with sigma
0.0001 and slack 0.005 to make paired descent cases at those sizes. The benchmark
certifies both read paths and times descent separately from repair and certification.

The opt-in solver reuses a simplex basis across contact linearizations with compatible
row statuses. It drops linear rows that hold over the entire trust box, including
alternate absolute-value branches whose sign cannot switch within the step. The full
packing still goes through the existing geometric acceptance test.

```powershell
.venv\Scripts\python.exe scripts/run_hopper.py --n 738,850 --sigmas force --fast-slp --workers 3
.venv\Scripts\python.exe scripts/benchmark_force_descent.py --n 738 850 --seeds 0 --slacks 0.005 --sigmas 0.0001 --compare --output experiments/slp_replay.csv
```

The fast hopper saves certified gains of at least 1e-9 in `data/candidates/` and logs
to `experiments/log_codex.csv`. The per-trial measurements are in
[docs/slp_force_benchmark.csv](docs/slp_force_benchmark.csv).

| n | Baseline descent | Fast descent | Certified side versus baseline |
|---:|---:|---:|---:|
| 415 | 205.30 s | 117.29 s, warm prototype | +2.56e-10 |
| 582 | 67.62 s | 34.08 s, screened warm | within 2e-15 |
| 738 | 869.94 s | 913.11 s, warm prototype | −9.27e-8 |
| 850 | 338.26 s | screened warm exceeded the baseline and was stopped | hybrid IPM pilot took 129.27 s and finished +1.77e-8 |

These rows use one repaired seed per size. Four of five completed warm-prototype
comparisons met the 1e-9 side threshold. The exception was the lighter n = 415 kick
(+7.89e-7). No trial improved the store by 1e-9. Task 3 remains open for a substantial
large-n speedup. The logs record the rejected restricted-angle and interior-point
pilots. Try rank-safe basis repair on cached successful kicks to compare the LPs
without rerunning repair.

### Codex research on force-kick repair

On the `b1d8bd2` store, the old float64 repair rejected mild kicks at n = 582, 738
and 850 because it required a zero penalty at twice the requested clearance.
At slack and sigma 0.01, the n = 738 and 850 runs stopped after 104–121 L-BFGS
iterations with positive clearance and residuals around 1e-15. Every diagnostic
run stopped before the 1,000-iteration cap. The n = 850 seed from the old default
distribution also showed a genuine overlap of about 8.4e-10 after optimization.

Force mode now moves only squares in the kicked disc plus a 1.5-unit margin,
with a 3.0-unit margin retry. The optimizer reuses a sparse graph of all pairs
that could meet within its movement bounds. It targets 1e-7 clearance locally,
accepts a residual small enough to retain a positive gap, and checks the whole
packing before SLP. Workers cache force weights by packing coordinates.

The repair sweep used seeds 0–5, slack 0.005/0.01/0.02, sigma 0.01/0.03/0.08 and
fixed radii 1.5 and 3.0. Pooled across the grid, repair succeeded in 139/144,
135/144 and 3/144 kicks, respectively, with mean repair times of 0.41 s, 0.84 s
and 7.23 s. The table shows the selected slack and sigma, 0.005 and 0.01. The
0.005 slack already repaired 46/48 kicks and starts descent closer to the store
side than the larger slack settings. The production radius is uniform from
1.5 to 3.0. Times exclude the force LP.
[Full repair sweep](docs/force_repair_sweep.csv).

| n | Radius 1.5, repaired and mean seconds | Radius 3.0, repaired and mean seconds |
|---:|---:|---:|
| 415 | 6/6, 0.31 s | 6/6, 0.36 s |
| 582 | 6/6, 0.32 s | 6/6, 0.23 s |
| 738 | 5/6, 0.99 s | 5/6, 1.07 s |
| 850 | 6/6, 0.11 s | 6/6, 0.19 s |

```powershell
.venv\Scripts\python.exe scripts/run_hopper.py --n 415,582,738,850 --sigmas force --fast-slp --workers 3 --hours 0.5
.venv\Scripts\python.exe scripts/benchmark_force_descent.py --seeds 0 1 2 3 4 5 --slacks 0.005 0.01 0.02 --sigmas 0.01 0.03 0.08 --sweep-radii 1.5 3.0 --output experiments/repair_replay.csv
```

In force mode, the runner logs to `experiments/log_codex.csv` and saves certified
gains of at least 1e-9 to `data/candidates/`. The fast option enables basis reuse
at n = 415, where one matched replay was 9.4 s faster and certified 2.7e-6
smaller. At n = 582, the three matched fast descents took 242.3 s in total
against 184.7 s for standard SLP. Standard SLP also serves the larger sizes.

The throughput comparison uses the Task 3 default-kick baseline and the Task 4
production defaults on the same store snapshot. Each rate divides certified
descents by summed one-worker wall time for repair and descent, including
failed repairs. Certification time is excluded. These are short fixed-seed
samples, with one to three timed trials per size and configuration.
[Per-trial results](docs/force_repair_descents.csv).

| n | Repaired before | Repaired after | Descents/core-hour before | Descents/core-hour after |
|---:|---:|---:|---:|---:|
| 415 | 1/3 | 1/1 | 11.25 | 13.14 |
| 582 | 2/3 | 3/3 | 31.44 | 58.11 |
| 738 | 0/3 | 1/2 | 0.00 | 4.15 |
| 850 | 0/3 | 2/2 | 0.00 | 15.73 |

All successful repairs in these replays led to certified descents. No certified
gain reached the 1e-9 candidate threshold. The 63-test suite and a one-trial
force-mode CLI smoke test passed.

### Codex research on structural moves

The runner benchmarks row or column slides, tilted-band rotations, block rotations
between upright and nearby tilted orientations, local reflections, and relocation
from a crowded site to the largest sampled hole. It uses LP contact forces to sample
sites, then adds 0.015, 0.025 or 0.04 to the side and repairs within 1.5 units of the
old and new centres of the touched squares, with a 3.0-unit margin retry. Unordered
centres within 0.001 of the dilated incumbent skip descent. The runner checks both
official read paths, chains certified gains within a run, and saves them to `data/candidates/`.

The pilot, CDX-20261222-14, ran one trial per move at each of n = 110, 229, 295,
303, 371, 414, 456 and 585. It allowed up to 30 seconds of SLP per trial.
Row slide, band re-angle and region mirror repaired 6, 7 and 2 trials out of 8
respectively and certified 6, 7 and 1 layouts with centres differing from their
incumbents by more than 0.001. Block rotation and hole relocation each repaired
0 of 8. A band re-angle at n = 295 finished 2.3e-13 above its stored side.

CDX-20261223-01 ran three trials per move at each size with a 40-second SLP cap.
Row slides tried both local axes. Block rotations ranked proposals by initial
overlap and wall penetration, producing one new layout at n = 303. The closest
side in the follow-up was 4.35e-8 above the store for a region mirror at n = 229.
Hole relocation failed repair in all 32 trials across the two runs. The runner
omits it by default and accepts `--moves hole_relocate` for explicit experiments.

CDX-20261223-02 ran two trials per retained move and size with a 115-second SLP
cap. The three runs below pool 224 trials in 98.2 worker-minutes. The new-layout
column counts certified descents whose unordered centres differ from the trial's
incumbent at the 0.001 tolerance. CDX-20261223-03 replayed three seeds with longer
descent caps, bringing total runtime to 108.2 worker-minutes. The best certified
side gaps include the replays. No certified side improved the store.

| Move | Repaired / tried | New layouts / tried | Best gap | n |
|---|---:|---:|---:|---:|
| Row slide | 46/48 | 46/48 | +1.37e-7 | 585 |
| Band re-angle | 44/48 | 44/48 | +2.31e-13 | 295 |
| Block rotate | 1/48 | 1/48 | +2.34e-5 | 303 |
| Region mirror | 17/48 | 9/48 | +4.01e-8 | 229 |
| Hole relocate | 0/32 | 0/32 | | |

```powershell
.venv\Scripts\python.exe scripts/run_structural_moves.py --n 110,229,295,303,371,414,456,585 --hours 0.5 --workers 2 --seed 20261223
```

[Experiment log](experiments/log_codex.csv).

### Codex research on two-stage structural descent

The first stage compresses the box at three decreasing target sides with float64
L-BFGS-B. It evaluates SAT overlap penalties on the pairs that can meet within the
movement bounds, then separates residual contacts and checks the whole packing.
Exact SLP finishes the best feasible result. At n >= 600 it uses HiGHS interior
point with crossover and falls back to simplex on numerical failure. The forecast
uses recent accepted side decreases and the remaining iteration budget.

The six repaired inputs and accepted-step traces are in
`experiments/structural_descent/`. The [matched timing table](docs/structural_descent_benchmark.csv)
uses store snapshot `18f85b3`. The six exact-only replays all used their 380 SLP
iterations with the wall-clock limit removed. Their certified endpoints are the
original runner's outputs at that iteration limit.

I resumed all six exact-only endpoints at their saved trust radii for seven
minutes each. All six continuations reached that time limit. n = 462 first reached
within 1e-5 of the store at 714.3 total descent seconds, and all extended sides
remained above the 1e-6 threshold. The timing table includes the extended endpoints
from CDX-20261223-10.

The two-stage runs used 1,750.8 descent seconds against 6,090.6 seconds for
exact-only, a 3.48x speedup including the cutoff. Four two-stage replays reached
within 1e-6 of the store. The cutoff dropped the two band re-angles at n = 371 and
738. Both full controls finished above that threshold, at +6.07e-4 and +6.94e-6
respectively. The n = 371 row slide certified a side 1.63e-13 smaller than the
store, which is below score-reporting precision. The replay logs are
CDX-20261223-04 through CDX-20261223-08. The 84-test suite passed.

~~~powershell
.venv\Scripts\python.exe scripts/benchmark_structural_descent.py baseline --workers 2
.venv\Scripts\python.exe scripts/benchmark_structural_descent.py fast
.venv\Scripts\python.exe scripts/run_structural_moves.py --top-gaps 40 --hours 0.6666667 --workers 2 --seed 20261223
~~~

The runner defaults to two-stage descent. Pass `--descent exact` to reproduce
the original approach.

CDX-20261223-09 visited all 40 gap targets in 181 trials, using a 40-minute
scheduling window and 40 minutes 44 seconds including the final trials.
The sweep produced 94 certified descents and 86 new arrangements. Forty-two
descents finished within 1e-6 of the store. The forecast stopped one trial.
The certified candidate side changes were n = 636 −1.46e-8, n = 738 −5.23e-11,
and n = 582 −8.31e-13. The combined store score reduction would be about 5.8e-10.
The sweep candidates and the n = 371 replay candidate are in `data/candidates/`.

## Open tasks

For Codex (suggestions, choose and claim):

1. Skeletons other than one straight band: bent or split bands, bands between staggered upright blocks,
   several tilt angles. Start with n = 371 and 414 (large gaps, fast to test; n = 456 is only 0.0005 behind).
2. Explain a family: n = 228 and 534 both have side k + 0.596043117, and the best known side for n = 735
   is 27.596043117 (ours is larger). Find the rule and build 735 from it.
3. A faster exact descent for n >= 600: warm-started or decomposed LP.

For Claude:

1. Choose the next global search method (hopper from block-transfer packings gave nothing).
2. Certify and merge Codex candidates, submit to Kaggle after each real gain.

## Handover

| Date | From | Commit | What | Status |
|---|---|---|---|---|
| 12-21 | Codex | Working tree | Split-ribbon generator, runner, tests and six log rows. Run `.venv\Scripts\python.exe scripts/run_split_ribbon.py --aligned --stagger --seed 20261222`. The warm-start and end-fill settings used for the final pass are in CDX-20261221-05 and CDX-20261221-06. | Reviewed and pushed by Claude |
| 12-22 | Codex | Working tree | Force-descent benchmark and opt-in `scripts/run_hopper.py --sigmas force --fast-slp`. See the force-descent section and the Codex log. | Ready for review |
| 12-22 | Codex | Working tree | Task 4 local force repair, tuning sweep, and throughput replay. Run `scripts/run_hopper.py --sigmas force --fast-slp --workers 3` with the target list. See the force-kick repair section and CDX-20261222-10 through CDX-20261222-13. | Ready for review |
| 12-23 | Codex | Working tree | Task 5 structural moves, local patch repair, exact SLP runner and tests. Run `.venv\Scripts\python.exe scripts/run_structural_moves.py --hours 0.5 --workers 2 --seed 20261223`. See the structural moves section and CDX-20261222-14 through CDX-20261223-03. | Ready for review |
| 12-23 | Codex | Working tree | Task 6 two-stage structural descent, fixed-seed benchmark, and certified candidates for n = 371, 582, 636 and 738. Run `.venv\Scripts\python.exe scripts/run_structural_moves.py --top-gaps 40 --hours 0.6666667 --workers 2 --seed 20261223`. See CDX-20261223-04 through CDX-20261223-10. | Ready for review |
