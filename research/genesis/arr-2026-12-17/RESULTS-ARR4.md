# RESULTS: ARR-4, calibrating the whole-bar repeat decision (PREREG-ARR4.md)

## Run
- **Where:** PC job 9-1002-arr4, `scripts/pc/arr_train.py … variant=4`, on the GTX 1660 SUPER (CUDA), 63 s wall.
- **Single run.** No retry and no bug fix were needed.
- **Model:** 486,516 parameters. The data, split, vocabulary (3,360) and baselines reproduce ARR-3 exactly
  (Markov 4.4017; real test selfsim 0.1153 / 0.0707).
- **Raw output:** `arr4.json` (this folder). The weights are at D:\renat-models\arr\run4 on the PC only.
- **What changed vs ARR-3:**
  - (A) the auxiliary BCE was removed;
  - (C) one temperature on π, τ = 0.9, was chosen on the validation split only.

## Primary

| criterion | ARR-3 | ARR-4 | needed | result |
|---|---|---|---|---|
| 1a test bits | 3.0859 | **3.0872** | ≤ 3.1476 | met |
| 1b OOD folk bits | 2.6520 | **2.6566** | ≤ 2.7050 | met |
| 2 lag 4: sampled selfsim (real 0.1153) | 0.1684 | 0.1130 | | |
| 2 lag 4: \|gap\| | 0.0531 | **0.0023** | ≤ 0.0417 | met |
| 2 lag 8: sampled selfsim (real 0.0707) | 0.1169 | 0.0900 | | |
| 2 lag 8: \|gap\| | 0.0461 | **0.0193** | ≤ 0.0229 | met (small margin) |
| 3 verbatim 8-bar train-copy rate | 0.1% | 0.54% | ≤ 5% | met |

**Primary (all three): MET.**

## Also reported

| lag | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| real test | 0.074 | 0.103 | 0.115 | 0.071 | 0.045 |
| ARR-4, τ 0.9 (primary) | 0.089 | 0.101 | 0.113 | 0.090 | 0.053 |
| ARR-4 at τ 1 (diagnostic: BCE removal only) | 0.110 | 0.137 | 0.160 | 0.111 | 0.049 |
| ARR-3 | 0.133 | 0.167 | 0.168 | 0.117 | 0.052 |

- **Validation τ curve** (mean |gap| over the 5 lags):

  | τ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.25 | 1.5 | 2.0 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | mean \|gap\| | 0.044 | 0.038 | 0.024 | 0.014 | **0.0125** | 0.024 | 0.048 | 0.078 | 0.118 | 0.187 |

  The curve is smooth and monotone on either side of the minimum, so 0.9 is not a noisy pick: 0.8 is almost as good.
- **Joint repeat choices in the sampled bars (of 6,200):**
  - ARR-3: 1,805 (29%).
  - ARR-4 at τ 1: 1,658 (27%).
  - ARR-4 at τ 0.9: 1,234 (20%).
- **Mean π on test:**
  - ARR-3: generate 0.765.
  - ARR-4 raw: generate 0.774.
  - ARR-4 with τ 0.9: generate 0.802.
- **Bits at τ 1 (diagnostic):** test 3.0862, OOD 2.6532. Calibration costs only +0.001 / +0.003 bits.

## Reading
- **The temperature did the work, not BCE removal.**
  - Removing the auxiliary BCE barely changed π (generate 0.765 → 0.774) or the bits.
  - On its own it would NOT have met criterion 2: lag 4 gap 0.045 and lag 8 gap 0.040 (the τ = 1 row above).
  - So ARR-3's suspected cause 1, "BCE inflates π", was at most a minor factor.
- **The over-repeat is a free-running effect.**
  - The model's mean π is about right under teacher forcing.
  - In free sampling, though, repeats feed the return indicators and chain (cause 2).
  - Sharpening π toward generate by a single scalar (τ = 0.9) removes most of the chaining.
  - Because the bits barely move, this is close to free in likelihood.
- **Residual shape error.**
  - Lag 8 still over-repeats (0.090 vs 0.071; it passes with a small margin), as do lag 1 (0.089 vs 0.074) and
    lag 16 (0.053 vs 0.045).
  - Lag 2 and lag 4 are matched.
  - The same lag-8 overshoot was already visible on validation at τ 0.9 (0.089 vs 0.071), so it is a model
    property, not test noise.
  - A single scalar cannot fix the profile across lags. Flag-conditioning or scheduled sampling ((B), deferred) is
    the candidate if the lag profile matters.
- **Caveats:**
  - One training seed, one sampling seed and 200 plans.
  - The lag-8 margin (0.0193 vs 0.0229) is smaller than the rough sampling standard error with 200 plans (about 0.01, estimated, not measured). A rerun with another
    sampling seed could cross the threshold, so the lag-8 pass should be read as marginal.
  - No musical-quality claim (CREATE-7).
- **Recommendation:** ARR-4 (variant 4, τ 0.9) is the candidate arrangement planner. Nothing is promoted automatically. It is the best ARR on bits
  (≈ ARR-3) and the only one so far that matches real repetition statistics at lags 2–4.
