# RESULTS: ARR-3, a joint whole-bar return decision (PREREG-ARR3.md)

## Run
- **Where:** PC job 9-1001-arr3. `scripts/pc/arr_train.py` on the GTX 1660 SUPER (CUDA), in 81 s wall time.
- **Model:** 486,516 parameters. Data, split, vocabulary (3,360) and rhythm centres are the same as ARR-1/2. The
  baseline bits and the real self-similarity reproduce ARR-2 exactly (Markov 4.4017; real 0.1153 / 0.0707).
- **Raw output:** `arr3.json` (this folder). The weights are on the PC only, at D:\renat-models\arr\run3.
- **Single run.** No retry and no bug fix were needed.

| criterion | ARR-2 | ARR-3 | needed | result |
|---|---|---|---|---|
| 1a test bits (unseen songs) | 3.2747 | **3.0859** (−5.8%; −29.9% vs Markov) | ≤ 3.3402 | met |
| 1b OOD folk bits | 2.9245 | **2.6520** (−36.2% vs Markov) | ≤ 2.9830 | met |
| 2 lag 4: sampled selfsim (real 0.1153) | 0.0320 | 0.1684 | | |
| 2 lag 4: \|gap\| to real | 0.0834 | **0.0531** (−36%) | ≤ 0.0417 | **NOT met** |
| 2 lag 8: sampled selfsim (real 0.0707) | 0.0248 | 0.1169 | | |
| 2 lag 8: \|gap\| to real | 0.0459 | **0.0461** (+0.5%) | ≤ 0.0229 | **NOT met** |
| 3 verbatim 8-bar train copy rate | 0.2% | 0.1% | ≤ 5% | met |

**Primary (all three): NOT MET** (criterion 2).

**Also reported**

| | lag 1 | lag 2 | lag 4 | lag 8 | lag 16 |
|---|---|---|---|---|---|
| sampled self-similarity | 0.133 | 0.167 | 0.168 | 0.117 | 0.052 |
| real self-similarity | 0.074 | 0.103 | 0.115 | 0.071 | 0.045 |
| bars sampled by a joint repeat choice (of 6,200) | 384 | 477 | 534 | 339 | 71 |

- 4,395 of the 6,200 sampled bars came from the generate choice rather than a joint repeat.
- Mean π on test: generate 0.765; lag 1 0.043, lag 2 0.059, lag 4 0.070, lag 8 0.046, lag 16 0.018.

## Reading
- **The failure flipped sign.** The joint decision variable now *produces* whole-bar returns: lag-4 self-similarity
  went from 0.032 to 0.168. It now overshoots real music by about 1.5× at every lag, instead of undershooting by
  4× as ARR-2 did.
  - Lag 4 moved toward real (gap −36%).
  - At lag 8 the size of the error is unchanged, but its sign is reversed (+0.046 instead of −0.046).
- **Likely causes (not tested):**
  1. The auxiliary BCE (weight 0.5) supervises each π_L as an independent "is this a repeat" probability. That
     pushes π above the mixture-likelihood optimum.
  2. Free-running feedback: one sampled repeat sets the return indicators, which raise π again. Repeats chain
     (lag-1/2 overshoot 1.6–1.8×).
- **Better predictor.** As a *predictor*, ARR-3 is the best RENAT arrangement model so far, on both unseen songs
  and an unseen genre. Because the bar likelihood is exact, the bit gain is real, not an artefact of the
  evaluation.
- **No-iteration rule.** Per the prereg, nothing is tuned after this result. The calibration of π (the BCE weight,
  or sampling-time calibration to the train repeat rate) would need a new prereg, ARR-4.
- **Not shown:** musical quality (CREATE-7).

F-entry (for failures.md): ARR-3 joint whole-bar return choice improves bits (test 3.086, OOD 2.652) but sampled
plans now over-repeat about 1.5× (lag 4 0.168 vs 0.115, lag 8 0.117 vs 0.071). The selfsim-gap criterion is NOT
met. Suspected cause: the auxiliary BCE inflates π plus free-run repeat chaining. The next step is calibration, not
mechanism.
