# REC-3 results: rejected — the closed loop was worse than open-loop top-3 (12-14 23:15)
- Same G-R model, the same 114 goals, budget of 3 renders.
- Closed loop (propose → render → observe → re-propose; accept a move only if it gets closer): **54/114** (2.18 renders on average).
- Open loop (top-3 render-verify): **61/114**.
- McNemar loop vs open: 1:8, p = 0.039 → **rejected; the closed loop is significantly worse.**
- Causes:
  1. G-R was trained only on "single edit from the base state". In an edited intermediate state, an edit's effect differs from the training distribution (distribution shift).
  2. Greedy acceptance of a move that got closer trims the search space, so the top-K diversity is lost.
- Lessons and next:
  - Observation → revision loops need **training data in intermediate states** (sequential HER: generate multi-step trajectories and relabel; DAgger). The loop structure alone does not create intelligence.
  - The system default for now is open-loop top-K render-verify.
