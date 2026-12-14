# REC-5c results: no depth/recursion effect; the PORT > LOCAL effect weakens on a third test set (12-15 08:10)
New test works 16400–16699, 373 goals / 164 works.
| Arm | Parameters | Top-1 | vs LOCAL |
|---|---|---|---|
| PORT-T1 (1 round) | 0.54M | 95 | 34:24, p = 0.24 |
| **PORT-T3 (shared, 3 rounds)** | 0.54M | **102** | 53:36, p = 0.089 |
| PORT-T8 (shared, 8) | 0.54M | 94 | 33:24, p = 0.29 |
| PORTF-T8 (8 separate blocks) | 3.19M | 88 | 39:36, p = 0.82 |
| LOCAL | 0.54M | 85 | — |
- Reproducibility: retraining PORT-T8 with the same seed matches the REC-5 PORT model item for item (0 disagreements).
- **Prereg verdict:**
  - Depth needed (T8 > T1) **unconfirmed** (29:30).
  - Recursion efficiency: T8 (shared) vs F8 (6.8× the parameters) is 33:27, p = 0.52, not different → the **"same performance with fewer parameters"** criterion is met (shared ≥ non-shared). Recursion being itself an advantage is unconfirmed.
- **Topology effect over three tests (honest re-evaluation):**
  - REC-5: PORT 39 vs LOCAL 29 (p = 0.087).
  - REC-5b: 107 vs 88 (p = 0.032).
  - REC-5c: 94 vs 85 (p = 0.29).
  - **Pooled over 866 goals: 240 vs 202, 97:59, p = 0.003.**
  - The direction is consistent and the pooled result is significant. The REC-5b confirmation stands, but on the third set alone it is not significant, so **the effect size is about +4–9%, small.**
- Interpretation:
  - Paths are short (the processor right before vmix is usually 1–2 hops), so 1 round is enough. Depth and recursion cannot pay here.
  - Recursion would need long-range dependencies (long chains, feedback, modulation paths).
  - Shared weights (0.54M) matched the 3.19M non-shared model → **in compute terms, shared recursion is the better trade-off.**
