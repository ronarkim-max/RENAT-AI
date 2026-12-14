# HYB-1 prereg: neural structure choice + CMA-ES continuous tuning (12-15 00:30, before measurement)
User directive §3 (fusing neural nets with computational methods) and the DIFF-1 lesson (CMA is strong on continuous values).
- Same 114 goals (REC-2 test), the same G-R model, **24 renders per goal**.
  - (a) Network discrete: render G-R's top-24 (parameter × bin) and verify.
  - (b) **Network + CMA:** G-R picks the 2 highest-scoring parameters, then CMA-ES tunes those 2 continuous values (8 × 3 generations).
  - (c) CMA over all parameters (no network).
  - (d) Random 24 single edits.
- Success: any of the 24 renders reaches the goal (the system verifies with renders).
- Verdict:
  - **Fusion effective:** (b) > (a) **and** (b) > (c), McNemar p < 0.05 for each.
  - (b) > (c) but not (a) → "the network's structure choice is useful; continuous tuning is unconfirmed".
  - Otherwise rejected.
