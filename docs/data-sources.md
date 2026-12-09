# External data sources

Team decision (2026-12-07): published best-known packings from the literature may be used as starting
points, with citation. Everything that enters the store is re-certified with the official metric code,
and our own methods (constructions, corridor, optimisers, composition) are applied on top.

To keep this to *literature* and not other teams' competition work, we only use repository states from
**before the competition start (2026-10-21)**.

| Source | Version used | Licence | What we use |
|---|---|---|---|
| franciscouzo/square-packing — https://github.com/franciscouzo/square-packing | commit `5a299b4` (2026-10-20 22:35 UTC, "Reconcile packing bounds through 10000 and current record claims") | certificate format and verifier by Evan Daniel, MIT (BOUND_VERIFIER_LICENSE.txt) | `certificates/**/nN.cert`: exact rational witnesses (x, y, t = tan(θ/2)) for 717 values of n ≤ 1000 |

Background references for those packings: E. Friedman, "Packing Unit Squares in Squares: A Survey and
New Results", Electronic Journal of Combinatorics, Dynamic Survey DS7; D. Ellsworth's record table;
Evan Daniel, evand/square-packing (MIT).

Import: `python scripts/import_literature.py <checkout> --commit 5a299b4` (EXP-20261207-01): each witness
is dilated by 1 + 1e-14 about the box centre to open clearances (exact rational contacts do not
survive rounding to doubles), then certified. 501 packings improved the store, 0 failed certification.
Provenance of every imported packing is in the `source` column of `data/store/best/index.csv`.

## Public competition data (team decision 2026-12-07)

The team decided to also use **public competition data**: notebooks and datasets shared publicly with
all participants on Kaggle (allowed by the competition rules, section B.6: external data that is
publicly available to all participants at no cost). Every puzzle is offered to the store only if it is
strictly better, and it is certified with the official metric code first. The `source` column of
`data/store/best/index.csv` records `kaggle-public:<owner>/<notebook>` for every such packing.

| Source | Licence | Imported | Result |
|---|---|---|---|
| Kaggle notebook prvsiyan/a-square-deal-research-to-verified-packings, `submission.csv` output (downloaded 2026-12-07, public LB 22.081532965) | Apache 2.0 | `scripts/import_submission.py` (EXP-20261207-04 / -05) | 433 puzzles; store 22.6564 -> 22.0815329650 |

Read-path note: these files use 17-digit strings with clearances near 1e-16. They certify through the
raw-string path and through exact (`round_trip`) pandas parsing, but not through pandas' default fast
float parser. The notebook's leaderboard score shows that Kaggle does not apply the default parser,
so certification now uses raw + round-trip paths (see `validate/kaggle_path.py`).
