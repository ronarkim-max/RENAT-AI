# PREREG ALIFE-2 (12-17): a novelty-directed learned proposal (IMGEP goal sampling + forward-model ensemble)

Written and pushed **before** any counted run. Code is frozen at this commit: `scripts/alife/alife2.py`. It imports
the unchanged `lenia.py` and `alife1.py`.

## Why
- **ALIFE-1 S2 failed** (L 123.2 vs ME 126.4 distinct cells).
  - The kNN "predicted new cell" term was ≈ 0, so L only selected viable mutations.
  - Diagnosis: L had no *direction*.
- **Absorbed method (no download, method only):**
  - Intrinsically motivated goal exploration (IMGEP; Baranes & Oudeyer 2013, Forestier et al. 2017; on Lenia,
    Reinke et al. 2019): sample a goal in outcome space, then use a learned model to pick the parameters
    predicted to reach it.
  - Ensemble disagreement / expected novelty as a curiosity signal (Pathak et al. 2019; MAP-Elites with surrogate
    ensembles, e.g. DSA-ME / SAIL).
  - RENAT-own code is about 200 lines of numpy, because downloads need approval.

## Setup (fixed)
- **Executor, descriptors, viability, 625-cell grid, batch 50, budget 1500 sims/seed:** all identical to ALIFE-1.
- **New evaluation seeds:** 10, 11, 12, 13, 14.
- **Arms:**
  - **R and ME:** re-run with the unchanged `alife1.run`.
  - **G (primary new arm, online model only):**
    - 300 random warm-up sims, as in ME.
    - Then, per batch of 50, fit an ensemble of 8 random-Fourier-feature ridge regressors on **this run's sims
      only**. Rows are bootstrapped. Bandwidths are geomspace(1, 4). Each member predicts:
      - P(viable);
      - continuous bin coordinates z ∈ [−0.5, 4.5]⁴, where round(z) = cell.
    - Per slot:
      - Sample an **empty goal cell** on the frontier: L1 distance 1–2 from a filled cell in bin-index space.
      - Generate 120 candidates: mutations with σ ∈ {0.04, 0.08, 0.16} of the 5 elites whose cells are nearest
        the goal.
      - Simulate the candidate maximising
        P(viable) × (0.5·mean_e exp(−‖z_e − goal‖²/2) + 0.5·fraction of members predicting an empty cell).
  - **GP (secondary arm, transfer):**
    - Same as G, but the ensemble is also trained on the 22,500 ALIFE-1 traces (seeds 0–4, disjoint from the
      evaluation seeds).
    - ME does not get this data, so GP measures *prior data + steering* and is not a pure method comparison.
- **Model queries cost no simulations,** so the budget is equal in simulations, not in wall time. This is the same
  convention as ALIFE-1.

## Disclosed pilots (not counted)
1. **Offline model check on existing ALIFE-1 traces (no new sims):** train on seeds 0–3, test on seed 4.
   - Exact-cell accuracy is low: 0.14 for RFF with bandwidth 1–2, 0.16 for kNN-5.
   - Per-dimension MAE is 0.3–0.7 bins.
   - Bandwidths 8–20 were clearly worse (exact 0.02), so the ensemble bandwidth range was changed from
     geomspace(2, 12) to geomspace(1, 4).
   - **Implication:** the genome→cell map is noisy (genome-hashed initial noise), so "goal hit rate" is expected
     to be low. The bet is that the expected-new-cell direction still helps.
2. **Smoke test, seed 99, budget 400** (final code): distinct cells R 38, ME 46, G 62, GP 69. R and ME match the
   ALIFE-1 smoke exactly. Timing was about 7–9 s per arm.

## Primary (P)
G fills more distinct viable cells than ME at 1500 sims on **≥ 4 of 5** evaluation seeds, *and* the mean of the
per-seed ratios G/ME is **≥ 1.10**.

## Secondary
- **S1:** GP vs ME, same criterion. Reported as transfer plus steering.
- **S2:** G vs R and GP vs R, with the ALIFE-1 criterion (5/5 and mean ratio ≥ 1.25).
- **S3 (robustness):** G/ME and GP/ME recounted with 3 and 8 bins per descriptor. Report wins and ratio.
- **S4 (no threshold):**
  - **creature-like ("localized") cells:** ncomp ≤ 4 and occ < 0.2, per arm;
  - viable fraction;
  - discovery curves;
  - **mechanism check:** new-cell rate per post-warm-up proposal for G and GP vs ME, and the goal-hit rate.
- **Memory and CPU:** RSS is kept under 1 GB. About 20 runs of roughly 30 s each at nice 19.

## Limits stated in advance
- The same limits as ALIFE-1 apply: hand-made 4-d descriptors, a persistence-based viability test, no
  visual/aesthetic or FM judgement.
- The frontier goal sampler is defined on the same 5-bin grid that is scored, so S3 (3/8-bin) checks whether the
  gain is only grid-fitting.
- **If P fails,** the verdict is NOT MET with an F-entry. No re-tuning on the evaluation seeds.
