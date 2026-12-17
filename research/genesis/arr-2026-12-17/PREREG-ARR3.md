# PREREG: ARR-3, a joint whole-bar return decision (written 12-17 16:25 KST, before any ARR-3 number)

ARR-2 (pointer/copy per role) predicts better (test bits 3.2747) but sampled plans still repeat about 4× less than
real arrangements: lag-4 self-similarity 0.032 vs real 0.115, lag-8 0.025 vs 0.071 (F-051). Diagnosis in
RESULTS-ARR2: the 5 roles decide to repeat independently, so a whole-bar return rarely happens in free sampling.

## Absorbed mechanism
- A **joint, bar-level latent choice** z_t ∈ {generate, repeat bar t−L for all roles}, L ∈ {1, 2, 4, 8, 16}.
  - This is the copy / pointer-generator idea (See et al. 2017) lifted from the token to the whole bar.
  - It is also the "decide the section-level repetition first, fill in bars second" structure of hierarchical
    music models (MusicVAE's conductor; the repetition-aware planning of Music Transformer and of PDMX/structure
    work). Here the higher level is a single categorical per bar, not a second network.
- **Exact mixture likelihood:**
  p(bar_t) = π_gen · Π_r p_r(token_r) + Σ_L π_L · 1[bar_t = bar_{t−L}].
  - p_r is the ARR-2 per-role pointer/copy mixture, unchanged.
  - π comes from a head on the GRU state.
  - Reported bits = −log2 p(bar_t) / 5, the same per-role-bar unit as ARR-1/2.
- **Explicit supervision:** an auxiliary binary cross-entropy (weight 0.5) on each π_L against the label "bar t
  equals bar t−L (all 5 roles)".
- **Return-awareness input:** 5 indicators per input bar, telling whether it equals the bar 1, 2, 4, 8 or 16 earlier
  (whole bar).
- **Sampling** follows the generative story: first draw z_t from π. If it is a repeat, copy bar t−L. Otherwise draw
  the 5 roles from p_r. Temperature 1.0 everywhere.

## Same as ARR-1/2
- Data var/arr/arr1.npz; split; held-out folk genre; vocabulary.
- Rhythm centres recomputed with the same seed and code.
- Baselines; 6 epochs; Adam 2e-3; batch 64; GRU H 192, E 48, tied head. Parameter cap ≤ 1.5 M (assert).
- **T3 procedure:** 200 plans of 32 bars, temperature 1.0, the first bar from a random train song. "Real" is the
  first 32 bars of test songs. Self-similarity at lags 4 and 8; verbatim 8-bar windows found in train.
- **Run:** on the PC GPU (GTX 1660 SUPER) through the job runner, `scripts/pc/arr_train.py`, which is self-contained
  and copies the code of scripts/arr/arr1.py. CUDA versus CPU and float nondeterminism are the only intended
  differences.

## Primary (all must hold)
1. Test bits ≤ 3.2747 × 1.02 = 3.3402, AND OOD folk bits ≤ 2.9245 × 1.02 = 2.9830.
2. |selfsim − real| reduced by ≥ 50% vs ARR-2 at both lags. ARR-2 gaps: lag 4 0.0834, lag 8 0.0459, so the gaps
   must be ≤ 0.0417 (lag 4) and ≤ 0.0229 (lag 8). Real values are recomputed in the run and should be identical
   (0.1153 / 0.0707).
3. Verbatim 8-bar train-copy rate ≤ 5%.

## Also reported, not primary
- The mean π for each lag on test.
- The sampled self-similarity at lags 1, 2 and 16 vs real.
- The Markov T3 numbers.
- One retry is allowed only for a crash or bug, with the same seeds. The criteria are not changed after any result.
- **Not claimed:** musical quality, which needs listening (CREATE-7).
