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
