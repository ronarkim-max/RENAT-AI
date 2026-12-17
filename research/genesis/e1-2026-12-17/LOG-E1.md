# E1 execution log (implementation of PREREG-E1.md; no criteria changed)

## Step 1: reach probes and sealed sets (12-17 10:23–11:00)
**Probes**

| depth | sims | valid | time |
|---|---|---|---|
| 1 | 200,000 | 103,403 | 611 s |
| 2 | 200,000 | 119,869 | — |
| 3 | 200,000 | 125,221 | — |

- 600k simulations in 2,085 s (cap 1.5 h).
- Depth 2/3 compose a uniformly drawn valid previous-depth result with a random part. Seed 12017.

**Sets**
- 504 combinations observed. Candidates: not in memory, ≥ 2 observations, exclusions applied (strict 30, locked T3v3,
  unseen-8, INV-7 practice, is_eval_combo).
- Split: E1-dev-new **105**, E1-final **114** (sealed); L-approx 6 (dev 2, final 4, sealed).
- sets.json sha256: 07cc4900c8618bcf2596f13f9ae04c1e9e69e64d071297335324d39f79a37457. The file stays in var/e1 (local).
  The guard file FINAL-OPENED is absent, so e1_run refuses to evaluate final and lapx_final.

**Implementation interpretations** (fixed before any training):
- L-approx is defined as candidates (same exclusions, ≥ 2 observations) seen only at depth 3. Its combinations are
  split by the same hash: lapx_dev may be used in dev; lapx_final is sealed with E1-final.
- L-approx combinations are scored separately and are not part of dev_new/final.

**Count consequence (prereg §5, §8.1):**
- E1-final has 114 combinations, not about 16. Power will be much higher.
- The final evaluation cost scales proportionally, as §8.1 allows.
- The dev budget (≤ 4.5 h for 3 iterations) cannot cover 113 dev combinations × 5 seeds × 8 arms each time.
  Iterations 1 and 2 therefore use unseen-8 plus a fixed 24-combination subset of dev_new: the first 24 by SHA-256
  of the combination key. Iteration 3, which feeds the power estimate, uses all 105 dev_new combinations.

## Step 2: training data (11:00–11:30)
- 400,000 simulations in 1,524 s (cap 1 h). 101,243 valid trajectories kept (depth 1–2, every step executed).
  56,395 were dropped whole because a measured combination was excluded; about 25% of all combinations are
  is_eval_combo.
- Invalid attempts are kept as validity-only rows for F.
- Replay audit: 1,000 rows, **0 mismatches**.

## Step 3: shared surrogate F (frozen)
- 76,554 parameters; 9 s training on 332,898 executed compositions (20k validation).
- Validation results:
  - validity accuracy 0.722;
  - normalised descriptor MSE 0.428;
  - per-key category agreement of predicted vs true descriptor: pace 0.73, regularity 0.69, memory 0.75, gain 0.56,
    step 0.61, drift 0.70;
  - **all-6 exact 0.17**.
- **Consequence (prereg §7, "F 오차 큼"):** F is a weak stand-in for execution. T1E and the noexec controls are read
  as "limited by surrogate quality", and the H-X effect will partly measure F's error.

## Step 4: dev iteration 1 (11:30–13:10), training seed 0, 5 search seeds, unseen-8 + dev_sub (24)
**Training**

| arm | parameters | training time |
|---|---|---|
| A0 | 0.524 M | 534 s |
| A | 0.524 M | 671 s |
| B | 0.326 M | 41 s, 6 epochs, loss still falling |
| C | 0.384 M (S_C + G) | 43 s, loss still falling |

**T3: exact-match rate per combination (mean over search seeds); median seconds per wish**

| arm | unseen-8 | dev_sub | median s |
|---|---|---|---|
| A0 | 0.175 | 0.125 | 1.4 |
| **A** | **0.425** | **0.167** | 5.5–5.7 |
| B | 0.100 | 0.050 | 0.8 |
| C | 0.100 | 0.125 | 0.8 |
| B-noexec | 0.100 | 0.025 | |
| C-noexec | 0.125 | 0.108 | |
| C-shuf | 0.025 | 0.050 | |
| C-oracle | 0.225 | 0.158 | |

**Required iteration-1 measurement, A0 vs A (grow effect):**
- +25.0pp on unseen-8 (p = 0.06, CI [5, 45]) and +4.2pp on dev_sub.
- Grow helps. On unseen-8, 13 of A's 17 hits are at depth 2–3.
- For reference, the best earlier INV design on unseen-8 was 36/120 = 30%.

**Dev reading (not a judgement):**
- B and C are below A. Their training was about 15× shorter (6 epochs, still falling), so iteration 2 changes only
  the B/C/G epochs (6 → 60).
- C-shuf is below C, so the subgoal content is used. C-oracle is above C, so subgoal prediction is part of the
  bottleneck.

**T1E** (0 sims to build, K = 10 scored): A0 0.05/0.03, A 0.03/0.04, B 0/0, C 0/0.03. The near-zero values are
limited by F (all-6 exact 0.17).

## Dev iteration 2 (13:10–14:00): only change B/C/G epochs 6 → 60 (≈ 6 min each); A0/A models and rows reused from dev 1
| arm | unseen-8 | dev_sub |
|---|---|---|
| B | 0.075 | 0.075 |
| C | 0.125 | 0.083 |
| B-noexec | 0.075 | 0.017 |
| C-noexec | 0.050 | 0.042 |
| C-shuf | 0.000 | 0.067 |
| C-oracle | 0.100 | 0.092 |

T1E: B 0 / 0.008, C 0 / 0.

**Reading:** 10× more training did not move B or C materially. Their gap to A (0.425 / 0.167) is not
undertraining. It comes from the step-synthesis family itself: no learned verification before execution, while A has
the reranker.

## Dev iteration 3 configuration (fixed now, before running it)
- B/C/G at 60 epochs (dev 2). Search CFG unchanged: beam 4, per_state 6, k_sub 4, eps 0.25, 300 samples per step.
  A/A0 as in dev 1.
- A is trained with seeds 1 and 2 for the training-seed variance.
- Evaluation: unseen-8 plus the **full** dev_new (105) for A0, A, B and C (seed 0); A seeds 1–2 on dev_sub. These
  feed the power estimate (§6.2).

## Dev iteration 3 (13:00–15:05): unseen-8 and full dev_new (105), training seed 0; A seeds 1 and 2 on dev_sub
| arm | unseen-8 | dev_new (105) | median s |
|---|---|---|---|
| A0 | 0.175 | 0.152 | 1.4 |
| **A** | 0.425 | **0.229** | 5.5–5.7 |
| B | 0.075 | 0.091 | 0.8 |
| C | 0.125 | 0.074 | 0.8–0.9 |

dev_new comparisons (dev values; not a judgement):

| comparison | Δ | p | CI |
|---|---|---|---|
| A − A0 | +7.6pp | 0.0005 | [3.4, 12.0] |
| B − A | −13.7pp | | |
| C − B | −1.7pp | | |

A's training-seed spread on dev_sub: seed 0 = 0.117, seed 1 = 0.158, seed 2 = 0.142.

## Step 5: power (§6.2)
- Inputs:
  - A's per-combination rates on dev_new, Beta(0.13, 0.43), mean 0.234;
  - training-seed SD 0.095 (from dev_sub seeds 0–2);
  - heterogeneity SD 0.275 (per-combination B/C − A).
- Simulated n_final = 114 with a true +10pp effect: **power = 1.00** (Holm-adjusted sign-flip p < 0.05, 2,000
  simulations). With the cluster-bootstrap CI also required: 0.99.
- For context, the chance that a true +10pp effect also *shows* Δ ≥ 10pp is 0.67. That is a property of rule 5.3-1,
  not of power.
- **≥ 0.8, so no amendment is needed.** E1 proceeds as preregistered.

## Step 6: final configuration
Committed as FINAL-CONFIG.json, with code sha256 for every E1 script and the core genesis modules, before
FINAL-OPENED is created.
