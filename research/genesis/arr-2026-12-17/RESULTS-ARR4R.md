# RESULTS: ARR-4R, robustness replication of ARR-4 (PREREG-ARR4R.md)

## Run
- **Job:** a single PC job, 9-1003-arr4r (GTX 1660 SUPER), 3 min 14 s wall for all 3 training seeds. No retry and no bug fix.
- **Command:** `scripts/pc/arr_train.py MODEL:arr/arr1.npz MODEL:arr/run4r variant=4 seeds=101,102,103 samp=1001,…,1005`.
- **Raw outputs:**
  - `D:\renat-models\arr\run4r\seed<N>\arr4.json` (and the weights), on the PC.
  - Aggregate: `arr4r.json` (this folder), holding all 15 runs, the per-seed summaries, lags 1..16 and the SEs.
- **The code change does not alter default behaviour:** a CPU smoke test of variant 4 without the new arguments
  (30 songs, 1 epoch) gave JSON identical to the pre-change script.
- **Checks:**
  - Real test self-similarity reproduces 0.1153 / 0.0707.
  - The vocabulary is unchanged, because the k-means still uses seed 0.

## Primary

| | seed 101 | seed 102 | seed 103 | all 15 runs | needed |
|---|---|---|---|---|---|
| τ (fitted on validation) | 1.0 | 0.8 | 0.8 | n/a | n/a |
| test bits | 3.0931 | 3.0895 | 3.0849 | 3.0892 | ≤ 3.1476 |
| OOD bits | 2.6626 | 2.6669 | 2.6575 | 2.6623 | ≤ 2.7050 |
| lag 4: mean sampled (real 0.1153) | 0.1123 | 0.0897 | 0.1013 | 0.1011 | n/a |
| lag 4: mean \|gap\| (primary) | 0.0114 | 0.0256 | 0.0140 | **0.0170** | ≤ 0.0417 |
| lag 8: mean sampled (real 0.0707) | 0.0727 | 0.0659 | 0.0760 | 0.0715 | n/a |
| lag 8: mean \|gap\| (primary) | 0.0153 | 0.0074 | 0.0053 | **0.0093** | ≤ 0.0229 |
| copy rate | 0.20% | 0.40% | 0.18% | 0.26% | ≤ 5% |
| all criteria met | yes | yes | yes | yes | n/a |

- **P1 (mean over all 15 runs): MET.**
- **P2 (training seeds that meet all criteria): 3 of 3, so MET.**
- **ARR-4R: MET.** The ARR-4 result replicates.
- **Per-run view:**
  - 14 of 15 individual runs meet every criterion.
  - The exception is seed 101 with sampling seed 1003: its lag-8 gap is 0.0286, above the 0.0229 limit.
  - The largest single lag-4 gap is 0.0367, still under the 0.0417 limit.
- **Gap of the mean:** |mean sampled − real| is 0.0142 at lag 4 and 0.0008 at lag 8. ARR-4R used the stricter
  mean-of-|gap| above as primary.

## Sampling noise (200 plans per run)
- **Within-seed sampling SD of one 200-plan run:**

  | lag | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | SD | 0.011 | 0.011 | 0.010 | 0.013 | 0.009 |

  - At lag 8 this confirms ARR-4's unmeasured ≈ 0.01 estimate.
  - ARR-4's lag-8 margin of 0.0036 was therefore well inside one SD.
- **Per-seed SE of the 5-run mean:**
  - Lag 4: 0.006 / 0.004 / 0.003.
  - Lag 8: 0.009 / 0.004 / 0.002.
- **Between-training-seed SD of the seed means:**

  | lag | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | SD | 0.019 | 0.016 | 0.011 | 0.005 | 0.007 |

  At lags 1–2 the training seed matters more than sampling.
- **SE of the 15-run mean:** 0.003 at lag 4 and 0.003 at lag 8.

## Also reported
- **Mean sampled vs real test self-similarity, lags 1..16** (15-run mean / real):

  | lag | mean / real | lag | mean / real |
  |---|---|---|---|
  | 1 | .079 / .074 | 9 | .022 / .021 |
  | 2 | .101 / .103 | 10 | .029 / .034 |
  | 3 | .041 / .037 | 11 | .018 / .020 |
  | 4 | .101 / .115 | 12 | .036 / .047 |
  | 5 | .031 / .030 | 13 | .017 / .024 |
  | 6 | .042 / .042 | 14 | .024 / .028 |
  | 7 | .024 / .021 | 15 | .017 / .016 |
  | 8 | .072 / .071 | 16 | .052 / .045 |

  - The profile is close at every lag.
  - The model slightly under-repeats at lags 4 and 12, the bar-phrase multiples, and slightly over-repeats at lag 16.
- **Validation τ curves:**
  - Minima were at 1.0 (seed 101), 0.8 (seed 102) and 0.8 (seed 103).
  - The curves are not smooth: for seed 101, the objective was 0.0494 at τ 0.6 and 0.0469 at τ 0.7.
  - Neighbouring τ values often differ by less than the sampling noise of the objective.
- **Bits at τ = 1** (diagnostic): 3.0931 / 3.0853 / 3.0800 on test. Calibration cost ≤ +0.005 bits.
- **The original T3 block (generator seed 2), for each seed:**
  - Lag 4 / lag 8: 0.114/0.076, 0.069/0.050 and 0.099/0.063.
  - Seed 102's single run would have failed lag 4 (gap 0.046). This also shows how unreliable single 200-plan
    runs are.

## Reading
- **The ARR-4 result is robust.**
  - Bits are stable across training seeds: range 3.085–3.093 on test and 2.658–2.667 on OOD.
  - The repetition criteria hold with large margins once sampling noise is averaged.
  - ARR-4's lag-8 overshoot (0.090) was not a model property: it does not recur (seed means 0.066–0.076).
  - The earlier reading that "the same lag-8 overshoot on validation shows a model property" is withdrawn. A single
    sampling run cannot separate a model property from noise.
- **Correction to RESULTS-ARR4: the temperature is not always needed.**
  - Seed 101 chose τ = 1.0, meaning BCE removal alone, and still passed.
  - The size of the needed τ (0.8–1.0) varies with the training seed.
  - So "the temperature did the work" holds for ARR-4's seed (torch 0), not universally.
- **The τ fit is noisy.** With 200 plans per grid point, the validation objective differs between neighbouring τ
  values by about as much as its own sampling noise.
  - If τ selection is ever made a standing part of the recipe, fit it with ≥ 1,000 plans or several seeds.
  - This is not needed for the claim here, because the criteria pass at every τ that was chosen.
- **Rule for future ARR comparisons:** single 200-plan runs (SD ≈ 0.01) must not decide a criterion with a margin
  below about 0.02. Use ≥ 5 sampling seeds.
- **Caveats:**
  - There are still only 3 training seeds.
  - Musical quality is not claimed (CREATE-7).
  - Nothing is promoted automatically. ARR-4 (variant 4) remains the candidate arrangement planner.
- **Resources:**
  - PC: 3 min of GPU.
  - Sandbox: one CPU smoke test plus a default-path diff, nice 19, with a peak RSS of 1.5–1.7 GB. That is briefly
    over the 1.5 GB guideline, mostly from loading the data.
