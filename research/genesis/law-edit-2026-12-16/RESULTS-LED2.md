# LED-2 results (12-16 17:05 KST): the policy learned cause → operator mappings from experience, but full success does not rise; **rejected on the primary criterion**

- **Policy:** 26,369-parameter MLP, P(improve | observation, operator, slot). Trained on 228 k hindsight-labelled
  edits of random laws (7.2% of edits improve). Held-out skeleton AUC **0.83**.

**Repair of the 313 real T3 first attempts** (2 seeds, tries = 20, at most 3 steps):

| Arm | full success | accepted | mean category match | distinct successful laws |
|---|---|---|---|---|
| RAND (repair.py prior) | 15.5% | 72.0% | 0.464 | 89 |
| OPS-uniform (new operators, uniform) | 15.8% | 70.8% | 0.479 | 90 |
| **LED2** | **16.1%** | **75.6%** | **0.507** | 94 |
| LED2-shuf | 11.0% | 63.3% | 0.406 | 65 |

- **Primary (full success):**
  - LED2 vs RAND: 42 vs 38, p = 0.74. LED2 vs OPS-uniform: 45 vs 43, p = 0.92. **Rejected.**
  - LED2 vs LED2-shuf: 54 vs 22, p = 0.0003. The observation is used.
- **Secondary (reported, not criteria):**
  - Mean category match LED2 − RAND = +0.043 (Wilcoxon p = 0.0025).
  - Acceptance: LED2 vs RAND 99 vs 77 (p = 0.11); LED2 vs OPS-uniform 103 vs 73 (p = 0.029).
- **What the network learned (description):** the first successful edit per initial failure, with no cause → fix
  mapping written anywhere:
  - "not_steerable" → **insert u** (118 of the first successful edits). The output had no path from u.
  - "dead" → **scale** (83) and **output from a state variable** (41). The output stayed at a fixed point.
  - "passthrough" → **couple state variables** (28). The output followed u almost linearly.
  - So the policy learned the structural cause of each failure from 228 k self-run experiments and uses it: acceptance
    for not_steerable rises from 72% (RAND) to 84%.
- **Why full success does not move:** about 72–76% of episodes already reach acceptance. The remaining gap is hitting
  the exact target behaviour (6 categories: pace, regularity, memory, gain, step, drift). No arm reasons about *which
  structure produces which behaviour*. The edit content inside an operator is still random.
- **Next:** a behaviour model of the operator effect. Predict how each (operator, slot, content) changes the
  6 behaviour categories, a learned forward model of the laws, and choose edits that move the categories toward the
  target. This is the "predict the result of different edits" ability the user named. Prior art to check first:
  surrogate-assisted / model-based program evolution, and behaviour-predictive operator selection in QD (e.g. DCRL-ME,
  learned mutation operators).
