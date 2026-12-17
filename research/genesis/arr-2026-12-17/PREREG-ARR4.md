# PREREG: ARR-4, calibrating ARR-3's whole-bar repeat decision (written 12-17 KST, before any ARR-4 number)

ARR-3 (joint whole-bar return choice) gave the best bits so far: test 3.0859, OOD 2.6520. But its sampled plans
over-repeat about 1.5× real music: lag 4 0.168 vs 0.1153, lag 8 0.117 vs 0.0707 (RESULTS-ARR3). ARR-3 named two
suspected causes and did not test them:
1. The auxiliary BCE inflates π. It trains each π_L as an independent "is this bar a lag-L repeat" probability.
   - A bar that equals bars t−1, t−2 and t−4 at once gets three positive labels.
   - Under the mixture likelihood, those lags instead share one unit of responsibility, together with the generate
     path, whose per-role copy gates can also explain the repeat.
2. Free-running chaining: one sampled repeat sets the return-indicator inputs, which raise π again.

ARR-4 is calibration only. It adds no new mechanism.
- (C) below reuses the standard result that a single post-hoc temperature fitted on held-out data is a strong and
  low-risk calibrator (temperature scaling, Guo et al. 2017).
- The difference here is the target: we fit generative repeat statistics, not classification confidence.
- (A) follows the mixture-model view: π is a latent responsibility, so it should be trained by the marginal
  likelihood alone.

## Changes vs ARR-3 (variant 4; ARR-3 stays reproducible as variant 3, the default)
- **(A) Auxiliary BCE removed** (weight 0.5 → 0). Training is the exact mixture NLL only. Everything else is
  identical: architecture, return-indicator inputs, seeds, optimiser, 6 epochs, batch 64.
- **(C) One post-hoc temperature on π, fitted on the VALIDATION split only.**
  - Form: π_τ = softmax(log π / τ) over the 6 joint components (generate + 5 lags). Invalid lags stay masked.
  - τ is picked from the grid {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0}.
  - For each τ, sample 200 plans of 32 bars, the first bar drawn from a random train song, with the same sampler as
    test.
  - Objective: the mean over lags {1, 2, 4, 8, 16} of |sampled self-similarity − real VALIDATION self-similarity|.
    "Real validation" means the first 32 bars of the val songs with ≥ 32 bars.
  - Using all five lags, not just the two criterion lags, avoids fitting the criterion directly.
  - The τ with the lowest objective wins. A tie goes to the τ with the smaller |τ − 1|.
  - **No test or OOD number is used in this choice.**
  - The chosen τ is then used for the test plans and, so that the numbers stay consistent, for the primary
    likelihood (π_τ still sums to 1, so the bits remain exact).
- **(B) Not used.** Flag conditioning and scheduled sampling are deferred: (A) + (C) changes one training term plus
  one scalar, so the outcome can be attributed. If ARR-4 fails because the lag *shape* is wrong (something a single
  scalar cannot fix), (B) is the ARR-5 candidate.
- **Batched sampler (implementation only).** Plans are sampled 200 at a time on the GPU, with a separate torch
  generator (seed 1). Each step does the same thing as ARR-3:
  1. Draw z from π_τ.
  2. If z is a repeat, copy bar t−L for all roles; otherwise draw the 5 roles from the ARR-2 per-role mixture.
  3. Temperature 1.0 on the roles.

## Same as ARR-3
- **Data and model:** arr1.npz, split, held-out folk genre, vocabulary 3,360, rhythm centres (same seed and code).
  GRU H 192, E 48, tied head; parameter cap ≤ 1.5 M (assert).
- **T3 procedure:** 200 test plans of 32 bars. Real = the first 32 bars of the test songs; the real values must
  reproduce 0.1153 / 0.0707.
- **Copy rate:** verbatim 8-bar train windows.
- **Run:** a single run on the PC GPU (job 9-1002-arr4, `scripts/pc/arr_train.py … variant=4`). One retry is allowed,
  only for a crash or bug. Nothing is tuned after a test number is seen.

## Primary (all must hold; vs the REAL test values)
1. Test bits ≤ 3.0859 × 1.02 = **3.1476**, AND OOD bits ≤ 2.6520 × 1.02 = **2.7050** (both with π_τ).
2. |sampled selfsim − real| ≤ 0.5 × ARR-2's gap: **≤ 0.0417 at lag 4 and ≤ 0.0229 at lag 8.**
3. Verbatim 8-bar train-copy rate **≤ 5%**.

## Also reported, not primary
- Sampled vs real self-similarity at lags 1, 2, 4, 8 and 16.
- The validation τ curve.
- The chosen τ.
- Mean π (raw and π_τ) on test.
- The counts of joint choices sampled.
- Diagnostic only, after τ is fixed: test bits and test self-similarity at τ = 1 (BCE-removal alone). This
  separates the effect of (A) from that of (C). It is never used to pick anything.
- **Not claimed:** musical quality (CREATE-7).
