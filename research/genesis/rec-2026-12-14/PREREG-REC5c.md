# REC-5c prereg: depth, recursion (shared weights) and adaptive computation (12-15 06:20, before measurement)
REC-5b confirmed that port-typed graph reasoning works. Next question: does **repeating the same block (recursion)** matter, and how much depth is needed?
- Same data (rec5-all), 20 epochs. **New test works 16400–16699** (REC-5c only; not used by anyone before).
- Arms:
  - PORT-T1 (1 round of message passing)
  - PORT-T3 (shared, 3 rounds)
  - PORT-T8 (shared, 8 rounds = the existing PORT, retrained with the same seed)
  - PORTF-T8 (8 separate blocks, 6.8× the parameters)
  - LOCAL (reference)
- Verdict:
  - **Depth needed:** PORT-T8 > PORT-T1, p < 0.05 (voice paths are several hops long).
  - **Recursion efficiency:** PORT-T8 (shared) ≥ PORTF-T8 (difference not significant, or shared better) → the same result with fewer parameters, so weight-sharing recursion is a better trade-off.
  - Shared significantly better → recursion itself is an advantage.
  - Report parameters and inference time.
