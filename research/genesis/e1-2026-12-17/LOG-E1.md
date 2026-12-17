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
