# Squares in Squares — Kaggle

Pack n unit squares (n = 1..1000) into the smallest axis-aligned square.
Competition: https://www.kaggle.com/competitions/squares-in-squares

Score = Σ (L / √n − 1), lower is better. Grid baseline = 28.9377.

Plans and research live in the claude.ai project: `phase1-research-report.md`,
`phase2-algorithm-strategy.md`, `phase3-architecture.md`.

## Status

| Date | Experiment | Local official score | LB |
|---|---|---|---|
| 2026-12-06 | EXP-20261206-01 baseline (corner diamond + L-extension + deletion closure) | 28.0771035562 | **28.0771035562** (exact match) |
| 2026-12-06 | EXP-20261206-02 45° diagonal band (Göbel-type) + corner lattice fill + closure | 24.0995031296 | not submitted yet |
| 2026-12-06 | EXP-20261206-03 torch joint minimisation, random starts (n=11: 4 -> 3.9037) | 24.0704530546 | **24.0704530546** (exact match) |
| 2026-12-06 | EXP-20261206-04 corridor insertion (n = 11, 18, 19, 28, 39, 41) | 24.0198608607 | not submitted yet |
| 2026-12-06 | EXP-20261206-05 band scan with greedy per-layer trims (20 puzzles) | 23.9397466082 | not submitted yet |
| 2026-12-07 | EXP-20261207-01 literature import (pre-competition certificates, 501 puzzles) + closure | 22.6564284267 | not submitted yet |
| 2026-12-07 | EXP-20261207-04/05 public notebook import (prvsiyan/a-square-deal…, 433 puzzles) | 22.0815329650 | not submitted yet |

## Setup

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Linux / WSL2:
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

GPU (needed from Phase 5; the RTX 5060 requires CUDA 12.8+ wheels):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Daily workflow

```bash
python -m pytest -q                      # tests (fast)
python scripts/run_baseline.py           # run an experiment -> improves data/store/best
python scripts/run_bands.py --workers 8 --per-layer  # 45° band family scan (~15 min on 2 cores)
python scripts/run_torch_search.py --n 2-120 --walkers 1024 --seeds 4 --device cuda   # GPU search
python scripts/run_corridor.py --n 2-300 --walkers 256 --seeds 2   # insert one square into n-1
python scripts/build_submission.py       # build submissions/submission.csv + official score
kaggle competitions submit -c squares-in-squares -f submissions/submission.csv -m "EXP-..."
```
After submitting, the leaderboard score **must equal** the local official score. If it doesn't,
stop and investigate before doing anything else.

## Running on Kaggle's free GPU (until the laptop arrives, or in addition to it)

1. `python scripts/make_kaggle_bundle.py` creates `dist/sqpack-kaggle.zip` (code + tests + current store).
2. Upload it to Kaggle as a **private** dataset (e.g. `sqpack`). Share it only with your teammate.
3. Upload `notebooks/kaggle_gpu_search.ipynb` (Kaggle → Code → New Notebook → File → Import),
   add the dataset as input, set Accelerator = GPU, edit `N_RANGE`.
4. *Save Version → Save & Run All (Commit)*. It runs in the background for up to ~11 h.
5. Download `store_out.zip` from the version's Output, then locally:
   `python scripts/merge_store.py store_out.zip` (every packing is re-certified), commit, push.

Split the work between the two accounts with different `N_RANGE` values.

## Layout

```
src/sqpack/
  core/        Packing data model, vectorised geometry (corners, SAT, candidate pairs)
  validate/    official_metric.py (vendored, logic unchanged), fast_check, certify, kaggle_path
  construct/   constructive families (grid, corner diamond n=5, L-extension, deletion,
               45° diagonal band with corner lattice fill)
  store/       BestStore: best certified packing per n (never regresses)
  submit/      build submission from the store, score the file exactly like Kaggle
  experiments/ experiment IDs and experiments/log.csv
  search/      torch_engine.py: closed-form SAT penalty, compression, joint side minimisation,
               float64 polish (CPU or CUDA)
  compose/ polish/ viz/   (Phase 5, next)
data/store/best/   n_XXXX.csv + index.csv — the current best packings (git-tracked)
experiments/log.csv  one row per experiment (git-tracked)
```

## Rules we follow

1. Only **certified** packings enter the store. Certification runs the official metric code on
   both read paths: raw strings and `pd.read_csv` -> `to_csv`.
2. Keep a small clearance between squares. Exact contact between rotated squares cannot be
   certified, and the whole puzzle falls back to the grid score.
3. Every experiment gets an ID and a row in `experiments/log.csv`.
4. Data: our own constructions, published literature packings, and public competition data (notebooks /
   datasets shared publicly on Kaggle), all re-certified and with the source recorded per puzzle
   (see `docs/data-sources.md`).
5. Code stays inside the team: the repo is private, shared by the 2 Kaggle team members only.
