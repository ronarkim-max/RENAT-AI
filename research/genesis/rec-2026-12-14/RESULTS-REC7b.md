# REC-7b results: rejected — the soft gate collapsed too (g ≈ 0) (12-15 12:25)
| Model | REC-5c / 373 | REC-2 / 114 | mean g |
|---|---|---|---|
| MIX | 107 | 33 | **0.000** on both families (rounded to 3 decimals per item) |
| JOINT8 | 112 | 37 | — |
| JOINTLOCAL | 93 | 37 | — |
| Specialists | T8 94 / LOCAL 85 | G-R 44 / LOCAL 46 | — |

- **Verdict: rejected.**
  - REC-5c: 107 ≥ 112 − 2 fails (vs JOINT8 p=0.59).
  - REC-2: 33 < 44 (vs LOCAL p=0.011).
  - The gate does not differ between families: it collapsed to "trust the LOCAL readout" on every problem.
- The two collapses (ADAPT halting and MIX gating) have the same cause. With joint training, the LOCAL readout path is learned faster and early on looks good enough, so the gate is driven to one side.
  - Learning to choose computation per problem needs a training signal for the choice itself, e.g. per-problem regret of each path. That is the known fix in mixture-of-experts and ACT work (load-balancing / per-sample targets), not something to rediscover here.
- **Compute:** MIX ran 8 rounds on every problem and used none of them, so there was no saving. Mixing outputs ≠ reducing compute (user 11:18).
- **The single-edit / artificial-graph line ends here.** Results are preserved. Further adaptive-computation work moves to SYN-1, where the cost is real: renders (seconds each). An adaptive arm there stops rendering when a match is found.
