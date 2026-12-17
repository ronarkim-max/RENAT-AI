# PREREG ALIFE-1 (12-17): illumination search over RENAT's own Lenia executor

Written and pushed **before** any counted run. Code is frozen at this commit: `scripts/alife/lenia.py` and
`scripts/alife/alife1.py`.

## Why
- This opens RENAT's non-music line (artificial life) as a fourth medium in the AM-2 §C loop.
  - **Executor:** Lenia.
  - **RENAT-own descriptors:** used as the inverse-model stand-in until ASAL/CLIP is approved.
  - **Search:** it fills a behaviour map.
- Every simulated genome and its descriptors are saved as ALife traces for the later shared abstraction library.
- **Known prior result:** structured search beats random on Lenia (IMGEP 2019, Leniabreeder 2024). The ME-vs-R
  comparison therefore mostly checks that RENAT's executor and search behave as the literature says.
- **RENAT's own question:** does a *learned proposal* (L) beat random at equal simulation budget, and does it add
  anything over plain MAP-Elites?

## Setup (fixed)
- **Executor:** 64×64 torus, R=10, dt=0.1, T=200 steps, 3-ring kernel.
  - Genome: 6 numbers in [0,1] → mu, sigma (log scale), ring weights b2 and b3, init density, init patch size.
  - Init noise is seeded from the genome, so the program is deterministic.
- **Viable:**
  - mean mass > 1e-3 and occupied fraction < 0.6 at both t=100 and t=200;
  - mass(200)/mass(100) between 1/3 and 3.
- **Descriptors at t=T:**
  - occupied fraction;
  - centre-of-mass speed over the last 50 steps (on the torus);
  - mass CV over the last 100 steps;
  - number of connected components (wrapping).
- **Behaviour cell:** each descriptor in 5 bins, 625 cells. Edges are in `lenia.EDGES`.
- **Arms**, each with **1500 simulations per seed** in batches of 50:
  - **R:** uniform random genomes.
  - **ME:** MAP-Elites.
    - 300 random warm-up genomes.
    - Then a parent is drawn uniformly from the archive (one genome per filled cell) and mutated with Gaussian σ=0.08.
  - **L (learned proposal):** as ME, but 20 candidate mutations per slot are scored by a kNN surrogate (k=5) fit on
    *all genomes simulated so far in that run*.
    - Score = P(viable) × (0.3 + 0.7·[the predicted majority cell is not yet in the archive]).
    - The best candidate is simulated.
    - The surrogate's queries cost no simulations, so the budget is equal in simulations, not in wall time.
- **Seeds:** 0, 1, 2, 3, 4.

## Disclosed pilots (not counted)
- **Seed 999, 100 random genomes:**
  - 20 ms per simulation; 26 % viable.
  - Component counts were in the hundreds (noise-like soups), so the ncomp edges were set on a log scale
    (1.5 / 4.5 / 16.5 / 64.5). The occ, speed and cv edges were set from the pilot quantiles.
- **Smoke test, seed 99, budget 400:** distinct cells R 38, ME 46, L 46.

## Primary (P1)
At 1500 simulations, L fills more distinct viable cells than R **on all 5 seeds**, *and* the mean ratio
L/R ≥ **1.25**.

## Secondary
- **S1:** ME vs R, with the same criterion (all 5 seeds and mean ratio ≥ 1.25). Expected to pass from the
  literature.
- **S2:** L vs ME. "L adds value" if L > ME on ≥ 4 of 5 seeds and mean ratio ≥ 1.05. Otherwise L's gain over R is
  attributed to MAP-Elites, not to the learned proposal.
- **S3 (robustness):** P1 and S2 directions recounted with 3 and 8 bins per descriptor. Report whether the sign
  holds.
- **S4 (exploratory, no threshold):**
  - viable fraction per arm;
  - "localized" cells (ncomp ≤ 4 and occ < 0.2, i.e. creature-like rather than soup) per arm;
  - discovery curves.

## Limits stated in advance
- Descriptors are hand-made and low-dimensional. "Cell" means behaviour class, not visual or aesthetic novelty. No
  FM scoring.
- Viability is persistence over 200 steps, not proven long-term stability.
- No listener or viewer judgement is involved.
- **Budget:** about 15 runs × ~40 s at nice 19, well under the 40-minute cap.
