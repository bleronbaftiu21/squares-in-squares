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

- Own methods only. No new imports of public notebooks or public coordinates.
- Only packings certified by the official metric enter the store.
- Commits have Donart as the only author, with no AI co-author lines.
- Time a method for 20-30 minutes before any overnight run.

## State (2026-12-21, 23:30 CET)

- Store = leaderboard score: **22.0605145701** (rank about 192). About 190 teams sit near 22.0605.
- 20th place had 22.0452 on 2026-12-21, so we need about **-0.0153**.
- `docs/gap_targets.csv`: 327 puzzles where another team has a smaller side, 0.0389 in total,
  62% of it at n >= 600. Closing the 50 largest gaps completely would give 0.0161.
  `best_known_side` is only the number from Kaggle's per-puzzle leaderboard; we do not have those packings.

## In progress

| Who | What | Puzzles | Since |
|---|---|---|---|
| Claude | Region refill v1, discs R 3-6, Kaggle `sqpack-region-gpu` (R too large, no gain expected) | 40 largest gaps with n >= 600 | 12-21 23:12 |
| Claude | Region refill v2 @a4d037d, discs R 1.4-2.6, Kaggle `sqpack-region-gpu-b`, 2x T4, 30 min | 60 largest gaps | 12-21 23:20 |
| Codex | (claim here on `codex-research`) | | |

## Results on 2026-12-21 (details in `experiments/log.csv`)

| Method | Result | What it tells us |
|---|---|---|
| Delete one square from n+1, then SLP | 0 gains, 4 puzzles | the side does not shrink at all after one deletion |
| Strip cut and closure on the current store | 0 gains | exhausted |
| Kick around high contact-force squares, then SLP | 0 gains, about 200 trials, only n = 371 and 456 | small kicks fall back into the same packing (456 was already only 0.0005 behind) |
| Straight tilted band (30-45 deg) with greedy corner fill | 0.05-0.22 worse than the store, only 4 puzzles tried | this simple skeleton is too weak; other skeletons are untested |
| Adam side minimisation in float32 | +0.075 on n = 371 | too imprecise to finish a packing, use SLP for that |
| Region refill, local CPU check | R >= 3 almost never feasible; R 1.5-2.5 sometimes, new arrangements are rare | needs GPU volume |

Useful tools: `polish/slp.py` (closed-form gradients since @1b34663; about 2 s per LP at n = 738, the LP
solve dominates), `search/region_refill.py`, `compose/strip_cut.py`, `scripts/merge_store.py`.

## Open tasks

For Codex (suggestions, choose and claim):

1. Skeletons other than one straight band: bent or split bands, bands between staggered upright blocks,
   several tilt angles. Start with n = 371 and 414 (large gaps, fast to test; n = 456 is only 0.0005 behind).
2. Explain a family: n = 228 and 534 both have side k + 0.596043117, and the best known side for n = 735
   is 27.596043117 (ours is larger). Find the rule and build 735 from it.
3. A faster exact descent for n >= 600: warm-started or decomposed LP.

For Claude:

1. Read the v2 test, then decide on overnight GPU runs.
2. Certify and merge Codex candidates, submit to Kaggle after each real gain.

## Handover

| Date | From | Commit | What | Status |
|---|---|---|---|---|
| | | | | |
