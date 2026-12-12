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

## 2026-12-07 — After the literature import (22.6564)

Remaining gap to the per-puzzle board: n <= 324: ~0.02; 325-600: 0.20; 601-1000: 0.41.

Checked and found **no gain**:
1. **Second literature source** jlevy/squares (CC BY 4.0) at its last pre-competition commit (95df643,
   2026-10-20): known-best witnesses for n <= 324 plus a few others; none beats the store
   (franciscouzo already contains them).
2. **Asymptotic wasted-space constructions** (Erdos-Graham 1975; Chung-Graham 2009/2020;
   Wang-Dong-Li arXiv:1603.02368; Bui arXiv:2508.04603; McClenagan arXiv:2602.01484): tilted stacks of
   m+1 squares between two lines at distance m + f. At our sizes (side <= 32) one full-width strip gains
   only +1..+4 squares (e.g. side 24.93, strip height 4.93: 100 vs 96), while the board needs +24 for
   n = 600 at 24.932. These constructions matter only for much larger squares.
3. **Straight fault lines** (`compose/faultline.py`): 615 blocks from 543 donors; one block + grid refill
   and block pairs give no improvement.
4. **Core transplant**: keep a donor's tilted squares, change the side, refill with corner lattices
   (Voronoi-assigned or not, core anchored BL or centred). Refilling at the donor's own side already loses
   squares (n=600: 556 of 600; n=365: 341 of 365): the literature's upright regions are not plain
   corner lattices. No improvements on donors 365, 500, 600, 730.

## 2026-12-07 — At the public frontier (22.0815329650, LB rank 229)

* The union of every public notebook/dataset (prvsiyan/squares-verified-best-of-1105, 22.0815329650261)
  equals our store: no public source is better for any n.
* Squeezing public packings (joint side minimisation from the packing, float64) makes them worse by
  1e-4..3e-4 (n = 300, 450, 600): they are rigid (cf. the public "557/559 KKT-tight" audit).
* Gap to the per-puzzle board (2026-12-07): 1-200: 0.00017 (2 puzzles); 201-330: 0.0051 (24);
  331-500: 0.0126 (70); 501-700: 0.0111 (99); 701-1000: 0.0247 (171). Gaps below 1e-4 in side
  (35 puzzles) sum to only 3.8e-5 of score.
* Best CPU-sized targets: n in 155-330, especially 234 (side gap 0.018), 261 (0.0078), 240 (0.0051),
  209 (0.0049), 303, 273, 295.
* Corridor insertion on n = 234 from the public n = 233 packing: 205 of 233 squares free, no feasible
  result after 16 min on 2 CPU cores. Needs the GPU.

## 2026-12-07 — Top 200 is 1.37e-7 away (rank 200 = 22.0815328281, ours 22.0815329650)

* Contact clearances in the public packings are already ~1e-15 (542 of 559 non-grid puzzles below
  1e-14): a uniform shrink would gain only 1.2e-12 in total.
* `polish/slp.py` (sequential linear programming on linearised contacts, with both signs kept at the
  kinks of |cos D|, |sin D| and of the wall extents): on n = 647 and 692 the LP finds dL ~ -3e-13,
  i.e. the packings are KKT-tight. The board records for those n (9e-6 and 1.4e-5 better) are in a
  different basin; polishing cannot reach them.
* So even the tiny step to top 200 needs one genuinely new local arrangement, or a slightly better
  public source (three public notebooks score 22.0815329474, 1.8e-8 below us, not enough alone).

## 2026-12-07 — SLP bug found and fixed; LP basin hopper

- **Bug:** `slp_step` solved the LP unscaled. HiGHS' default feasibility tolerance (~1e-7) is far
  above the 1e-9..1e-15 clearances we need, so the LP silently violated contact constraints (e.g.
  predicted clearance -7.8e-9 where >= +7.8e-9 was required). Every such step overlapped and was
  rejected, so SLP stalled: a grid-dilated n=206 only recompressed to +6.7e-3 above its start.
- **Fix:** variables scaled by the trust radius (dz = r*u, |u|<=1), tolerances 1e-10, explicit
  post-solve violation check, curvature margin min_gap = 8 r^2 (second-order error of rotations is
  ~2.7 r^2), and a real trust region (radius doubles after a success). Now a dilated (+0.01) n=206
  recompresses to +7.6e-7 (kicked: +9.5e-8) in ~40 s. Tests: tests/test_slp.py.
- Store packings for 206, 269, 155, 199, 234, 261 remain KKT-tight with the fixed SLP (the earlier
  conclusion stands).
- **New:** `search/lp_hopper.py`: dilate -> kick -> torch repair -> SLP descent. Dilation is needed
  because ~1e-15 contacts give the squared penalty no gradient. With kick sigma 0.003 the trials
  return within 1e-6..1e-7 of the base (same basin): finding the records (2e-5 better) needs
  larger / structured kicks and much more compute (fan-out).

## 2026-12-09 — own work: SLP polish sweep wins; k^2+1 family

- Kaggle MODE polish on the merged public frontier (22.0771590121) found real descents (> 1e-11)
  on n=974 (1.56e-6), 805 (9.5e-10), 991 (6.8e-10): final 22.0771589622 (official, raw path).
- k^2+1 family (362..962): the public frontier uses fixed gadgets (f = side - k = 0.525339 for
  k=22,23; 0.511839 for k=25..27; 0.5032 for k=29..31). Records are lower (0.498476 for k=27,28,
  0.4894 for k=31): total available ~3.25e-3 in score on the new frontier.
- Structure (n=730): a parallelogram block of a lattice rotated ~21.7 deg (slope 2/5) plus upright
  columns with individual vertical offsets.
- `construct/tilted_core.py`: parametric generator (rotated-lattice parallelogram core + exact
  per-column upright fill). Random search reaches 725 squares at the public side for k=27 (needs
  730): random parameters are not enough. Next: mutate the public template (extract its core,
  add/remove boundary rows/columns, shift), re-fill uprights, compress with SLP.

## 2026-12-10 — cheap structural transfers: all negative on the 22.0771589622 frontier

- Tilted core of the public k^2+1 packings is not a rigid lattice: ~15 rows of 11-12 squares at
  ~21.7 deg, each row sheared (brick-like offsets), angles bend at the seams.
- Band deletion (remove a full upright row band + column band, width 0.9..2.2, shrink side): no
  straddler-free band exists in 842, 730, 962, 401 (uprights have per-column offsets) -> no gains.
- Monotonicity side(n) <= side(n+1..n+4): no violations. Strip addition (n, L) -> (n+floor(L+1)+floor(L),
  L+1): no wins. The frontier is closed under these transfers.
- Laptop deep polish (iters 400): n=805 -8.56e-9 (83 min), n=991 -4.3e-13.

## 2026-12-12 — insertion by growth (search/grow.py): negative so far

- Record gaps on the new frontier (n <= 423): ~0.0085 total; biggest 371, 414, 377, 401, 303, 295.
  For many of them the record side is only slightly above our side(n-1) (e.g. 303: record 17.8959,
  our 302 = 17.8700), which suggested "n-1 packing + one inserted square".
- `search/grow.py`: exact SAT for squares of different sizes; LP step maximises the size sigma of a
  new square while all squares move, side fixed. Verified on a grid hole (sigma 0.5 -> 1 in 2.6 s).
- On the real packings (dilated n-1 at side(n)-1e-7, 6-10 largest gaps each): sigma stalls at
  0.3-0.62 for 303, 371, 377, 295, 338, 414, 264, 341, 421. The frontier packings are too rigid for
  a local insertion; records need a different topology.
- Deep polish on 877/919 (cloud): only ~5e-14 gains. Our exact score 22.0748188490856 vs the
  "Two-Face v24" public file 22.0748188490939 (same frontier + our certified ulp-level gains).

## 2026-12-12 — MILP upright refill around the fixed tilted core (k^2+1, n=730): negative

- `construct/milp_refill.py`: max independent set of upright unit squares on a wall-aligned grid
  (step ~1/m, m x m window clique constraints, exact SAT exclusion against the fixed core).
  With the public 730 core (294 tilted squares) at the public side: m=2 -> 686, m=4 -> 677 squares
  (need 730); m=6 hits the 120 s limit. The public uprights use continuous per-column offsets
  that no grid captures (matches the public audit: 480 MIS MILP solves, 0 wins).
- Exact per-column fill (columns anchored to the walls, continuous vertical offsets) around the same
  core: best 699 over 60 splits x 2 orientations. The public packing mixes column regions and row
  regions; a refill must do both (and optimise the seam), which is the next step if continued.
