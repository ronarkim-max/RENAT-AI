# LED-1 results (12-16 16:32 KST): the observation is used, but the learned edit choice does not significantly beat repair.py's prior; **rejected on the primary criterion**

- **Policy:** 25,736-parameter MLP. Trained on 31,976 synthetic corruption pairs; 8,026 pairs on held-out skeletons.
- **Localisation on held-out skeletons:** top-1 0.552 (top-3 0.814) against 0.477 for the prior's majority choice
  ("out").

**Repair of the 313 real T3 first attempts** (2 seeds, so 626 episode-seeds; tries = 20, at most 3 steps, ≤ 61
simulations):

| Arm | full success (accepted + all 6 categories) | accepted | mean category match | distinct successful laws | median sims to first success |
|---|---|---|---|---|---|
| RAND (repair.py prior) | 12.6% | 69.3% | 0.443 | 73 | 22 |
| **LED** | **14.7%** | 69.5% | 0.454 | 88 | 17 |
| LED-shuf (another episode's observation) | 11.0% | 60.7% | 0.383 | 67 | 20 |

- **LED vs RAND:** 43 vs 30, p = 0.16. **Not significant: the primary criterion fails.**
- **LED vs LED-shuf:** 48 vs 25, p = 0.0095. The policy's output depends on the real observation: with a wrong
  observation, acceptance drops from 69% to 61%.
- **Diversity guard:** passed (88 ≥ 0.8 × 73). No mode collapse, unlike traj S1/S2.
- **Reading:**
  - Choosing *where* to edit from the observation is real but small.
  - The bottleneck is *what* to write. Every arm fills the chosen slot with a random sub-expression, and the
    causes of the real failures are structural and nameable:
    - "not_steerable" (77 of 313) means the output does not depend on u;
    - "dead" (136) means the state settles;
    - "passthrough" (59) means the output is a near-linear copy of u.
  - The next step therefore proposes the **content** from the diagnosed cause (for example, insert u where the
    output has no path to it; add a self-excitation term when dead), learned from which edits actually fixed which
    stages. This is cause-to-structure reasoning, not slot choice.
- **tries = 60 (reported only; up to 181 simulations, the repair.py setting):** the learned focus **hurts** at the
  larger budget.

  | Arm | full success | accepted | distinct successful laws |
  |---|---|---|---|
  | RAND | 26.2% | 92.8% | 156 |
  | LED | 24.0% | 83.7% | 146 |
  | LED-shuf | 20.6% | 75.9% | 125 |

  - LED vs RAND: 42 vs 56, p = 0.19. LED-shuf is below RAND: 32 vs 67, p = 0.0006.
  - Concentrating the edits on a few slots removes the exploration that the broad prior gets for free once many tries
    are allowed. **LED-1 is rejected at both budgets.**
