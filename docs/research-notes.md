# Research notes (findings that are not in the experiment log)

## 2026-12-06 — Where our gap is (vs per-puzzle board records, 498 listed puzzles)

Position in band = j / (2k − 1) for n = (k−1)² + j.

| band position | records | ours below grid | gap Σ ΔL/√n |
|---|---|---|---|
| 0.0 | 28 | 28 | 0.109 |
| 0.1 | 86 | 86 | 0.292 |
| 0.2 | 83 | 83 | 0.221 |
| 0.3 | 85 | 85 | 0.352 |
| 0.4 | 94 | 39 | 0.418 |
| 0.5 | 89 | 0 | 0.202 |
| 0.6 | 33 | 0 | 0.018 |

* Positions 0.0–0.3: we beat the grid everywhere but are ~0.06–0.08 behind in side length
  (e.g. n = k²+1: ours k + 0.57…0.71, public certificates k + 0.52, board < k + 0.5 for k ≥ 27).
* Positions 0.4–0.6: the board is slightly below the grid (n = 600: 24.932, n = 700: 26.897);
  we sit at the grid. Arslanov–Mustafin–Shangitbayev (EJC 28(4) P22, 2021) "squeezable"
  compositions give s(k² − k) < k but with tiny δ (0.002–0.017), far below the board's δ.

## 2026-12-06 — Negative results (do not repeat blindly)

1. **Single tilted band at 30°–44° + corner lattice fill** (`construct/tilted_band.py`): never beats the
   45° band on n ∈ {27, 50, 82, 145, 200, 290, 365, 500}. The staircase next to a non-45° band
   wastes more than the 45° staircase.
2. **Rational-slope "horizontal" bands** (slopes 1/2, 1/3, 1/4, 2/5, 1/5; up to 20 rows; offsets;
   row anchoring low/high/centre): at our current side we reach 724/730 (n = 730) and 592/600
   (n = 600). With upright columns stacked from a wall, the fractional leftover under/over the
   band costs ~0.5 per column per side, as much as at 45°. The good layouts must interlock the
   upright squares with the tilted rows (phase-matched notches) and handle band ends specially.
3. **Corridor insertion for n >= 42** (EXP-04, EXP-07): the donor n-1 plus one square never beat
   the stored side (insertions land 0.1-0.3 higher). It works for small n only (11, 18, 19, 28, 39, 41).
4. **Rigid corner groups + free band** (`search/rigid_groups.py`, 2026-12-07): from Goebel n = 493
   (22.7071), removing one band square and re-optimising with the corner groups translating rigidly
   ends at 22.720-22.731 (free radius 1.3 / 3.0 / 5.0), worse than the start; the record for n = 492 is
   22.6905. The band of 45-degree squares already has minimum thickness, and continuous relaxation from
   the Goebel packing does not reach the records' basin.
   Observation that motivated it (still true): within a band the records vary smoothly with D
   (K = 22: D=8 22.6905, D=9 22.7071 = Goebel, D=10 22.7305), while our sides take few discrete values.
5. **Seeded torch relaxation of constructions**: no improvement (rigid packings).
6. **float32 feasibility**: unreliable at coordinates ~4 with 1e-7 margins; always decide in float64.

## Ideas queued
* **Corridor / gadget optimisation:** freeze the two staircases of a band packing, re-optimise only
  the band corridor with free angles (torch engine with a frozen mask), and try to insert +1
  square at the same side. This is a smaller subproblem where breadth (many walkers) is affordable.
* Interlocking rational-slope bands: model the band boundary as a sawtooth, and align upright
  columns to the notches (per-column vertical offsets) instead of to the walls.
* Squeezable rectangle compositions (Arslanov et al.) for positions ~0.5: small but systematic gains.
