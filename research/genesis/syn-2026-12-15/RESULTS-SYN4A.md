# SYN-4 stage A (12-16 16:57 KST): residual-conditioned localisation misses its threshold; stage B not run

Held-out corruption pairs ep3 (3,000 pairs, seed 903). Heads on frozen m2 encoders, trained on ep1+ep2 (6,000 pairs).

| | top-1 node | top-3 node | edit kind (params / structure / width) |
|---|---|---|---|
| uniform node | 0.267 | 0.708 | — |
| ED-shuf (residual of another pair) | 0.486 | 0.869 | 0.453 |
| **ED (real residual)** | **0.575** | **0.928** | **0.798** |

- **Criterion A** (ED top-1 ≥ ED-shuf + 10 points): +9.0 points. **Not met.** Stage B (search at an equal render
  budget) is not run, as pre-registered.
- **What the residual does carry:** the *kind* of change (0.80 vs 0.45), i.e. whether the sound differs by
  parameters, by structure or by width. *Where* to edit comes mostly from the program-structure prior (0.49 without
  a real residual, against 0.27 uniform).
- **This agrees with LED-1 in the laws domain:** observation-conditioned slot choice gave little there too. The
  observation is informative about the **kind / cause** of the change, not about its position. Both lines therefore
  move to the cause → operator formulation (LED-2, running).
- **Caveat on data origin (user directive 15:41 §5):** ep3's targets come from the same memory generator as
  ep1/ep2, and nothing separates skeletons. A stage B on structurally unseen targets would have been required in any
  case.
