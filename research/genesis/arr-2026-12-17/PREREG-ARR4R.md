# PREREG: ARR-4R, robustness replication of ARR-4 (written 12-17 KST, before any ARR-4R number)

ARR-4 (variant 4) met all primary criteria (RESULTS-ARR4.md), but with one training seed (torch 0), one sampling seed
and 200 plans. Its lag-8 gap, 0.0193 against a limit of 0.0229, is marginal, and the sampling SE was not measured.
ARR-4R asks one question: does ARR-4 still pass with new training seeds and repeated sampling? Nothing is tuned.

## Frozen recipe (identical to ARR-4)
- **Variant 4:** auxiliary BCE off; the same architecture, data, split, vocabulary, optimiser, 6 epochs and batch 64.
- **Rhythm centres and vocabulary:** the k-means still uses numpy seed 0, so the vocabulary (3,360) and the tokens
  are identical to ARR-4.
- **τ:** fitted on VALIDATION separately for each training seed, exactly as in ARR-4.
  - Grid {0.5 … 2.0}; 200 plans per τ; calibration generator seed 1.
  - Objective: the mean |gap| over lags {1, 2, 4, 8, 16} vs real validation.
  - Ties go to the τ with the smaller |τ − 1|.
  - No test or OOD number is used to choose τ.

## Design
- **Training seeds: 101, 102, 103 (new).**
  - Each seed sets torch (weight init) and the numpy generator used for batch shuffling and calibration first bars.
  - The seed is applied after the k-means, so the centres do not change.
- **Sampling seeds: 1001–1005**, 200 test plans of 32 bars each.
  - Each sampling seed sets the torch sampling generator and a separate numpy generator that draws the first bars
    (random train songs).
  - This gives 3 × 5 = 15 runs.
- **Code change:** `arr_train.py` takes the new arguments `seeds=101,102,103` and `samp=1001,…,1005`.
  - It runs the seeds one after another in a single PC job, writing to `<out>/seed<N>/arr4.json`.
  - Without these arguments, variants 3 and 4 behave exactly as before.
  - The original ARR-4 T3 block (generator seed 2) still runs and is reported, but it is not part of ARR-4R.
- **One PC job:** 9-1003-arr4r. One retry is allowed, only for a crash or bug.

## Reported for each run
- Test bits and OOD bits (with π_τ). These depend only on the training seed.
- Chosen τ and the validation τ curve.
- Copy rate.
- Sampled self-similarity at lags 1..16, the real test self-similarity at lags 1..16, and the gaps.
- Joint choices.
- **Sampling SE:** for each training seed, the SD over its 5 sampling seeds divided by √5, at each lag; also the
  between-training-seed SD.

## Primary (ARR-4 criteria; real test selfsim 0.1153 / 0.0707)
- **Criteria:**
  - c1: test bits ≤ 3.1476 AND OOD bits ≤ 2.7050.
  - c2: lag-4 gap ≤ 0.0417 AND lag-8 gap ≤ 0.0229.
  - c3: copy rate ≤ 5%.
- **The gap is computed conservatively:** for a set of runs, gap_L = the mean over those runs of |sampled_L − real_L|,
  not |mean sampled − real|. The latter is also reported.
- **ARR-4R MET only if both of the following hold:**
  - (P1) c1, c2 and c3 hold on the mean over all 15 runs; AND
  - (P2) c1, c2 and c3 hold for ≥ 2 of 3 training seeds, each evaluated on the mean over its 5 sampling seeds.
- **Otherwise NOT MET.** An F-entry is then added at the end of RESULTS-ARR4R.md.
- **Not claimed:** musical quality (CREATE-7). Nothing is promoted automatically.
