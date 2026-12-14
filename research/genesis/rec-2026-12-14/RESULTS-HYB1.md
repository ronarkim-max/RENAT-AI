# HYB-1 results: rejected — CMA continuous tuning hurt at the same budget (12-15 03:15)
114 goals, 24 renders each.
| Arm | Success |
|---|---|
| (a) network discrete top-24 | **108** |
| (b) network picks 2 parameters + CMA (8 × 3) | 74 |
| (c) CMA over all parameters | 21 |
| (d) random 24 single edits | 84 |
- (b) < (a): significantly worse; CMA does not beat the network's discrete enumeration. **Verdict: rejected.**
- (b) > (c): the network's choice of *which* parameters is very useful (the dimension reduction alone lifts CMA from 21 to 74).
- **Cause (task bias):** the goals were built from **single edits on the same discrete bins** (×1/4, ×1/2, ×2, ×4), so exact answers sit on the grid. Discrete enumeration favors this by construction, and even random gets 84 with 24 renders.
  - CMA's continuous advantage can only be measured on **off-grid continuous goals** (e.g. external reference sounds, target values). HYB-2 will use continuous goals.
- What it does show: "the network decides which parameters to search, numerical optimization handles the values" helps over CMA alone by 3.5×. Yet a discrete grid that already contains the answer beats any continuous optimizer. The right computation depends on the structure of the problem, so choosing the computation must be learned: the core of the next HYB-2.
- Note: 108/114 at 24 renders means the system nearly saturates the task (ceiling, verified). Top-1 is 44/114 — **the gap between neural single-shot and system verification is large.**
