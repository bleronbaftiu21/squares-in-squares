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

## State (2026-12-22, 23:15 CET)

- Store: **22.0551797696**. Submitted and confirmed on Kaggle: 22.0551797720 (rank about 132).
- 20th place had 22.0440 on 2026-12-22, so we need about **-0.0112**.
- `docs/gap_targets.csv` was written before the 12-22 merge of public solutions, so its gaps are upper bounds.
  `best_known_side` is only the number from Kaggle's per-puzzle leaderboard; we do not have those packings.

## In progress

| Who | What | Puzzles | Since |
|---|---|---|---|
| Claude | Island GA on Kaggle GPU (`scripts/run_ga_kaggle.py`, code from the public grennwolf notebook), first 36 min test | ranked by gap | 12-22 23:08 |
| Codex | Raise the repair success rate of `run_hopper.py --sigmas force`; task 3 (`--fast-slp`) waits for review | 415, 582, 738, 850 | 12-22 22:58 |

## Results on 2026-12-22

- Force hopper, 4 Kaggle notebooks x 30 min, 110 puzzles that changed in the merge: 101 trials, 86 failed in
  the repair step, 1 gain (n = 530, side -5.7e-8). Not worth an overnight run until repair works more often.
- Codex task 3, warm-started LP: 1.75x at n = 415, 1.98x at 582, no speed-up at 738.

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
