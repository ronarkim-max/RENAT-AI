# LED-3 results (12-16 17:39 KST): the symbolic structure → behaviour surrogate does not predict the behaviour that matters; **rejected**

- **Surrogate:** 209 k-parameter MLP over 540 symbolic features. Trained on 86 k simulated laws and edits; 22 k on
  held-out skeletons.
  - Acceptance AUC **0.78**.
  - Categories on accepted laws: pace 0.983 / regularity 0.946 / memory 0.987. These are **at the majority-class
    rate** (0.986 / 0.953 / 0.988): those three categories barely vary among accepted random laws.
  - gain 0.462 (majority 0.470), step 0.441 (0.430), drift 0.477 (0.471). **No better than the majority class.**
  - All six right: 0.188.
- **Repair** (313 T3 failures × 2 seeds; tries = 20; 200 imagined candidates per step at 0.22 ms each):

| Arm | full success | accepted | mean match | distinct successful laws |
|---|---|---|---|---|
| RAND | 15.5% | 72.0% | 0.464 | 89 |
| LED2 | 16.1% | 75.6% | 0.507 | 94 |
| SUR | 13.6% | 74.8% | 0.492 | 72 |
| SUR-shuf | 14.4% | 75.2% | 0.485 | 80 |

- SUR vs LED2: 25 vs 41 (p = 0.064, the wrong direction). SUR vs RAND: 37 vs 49. SUR vs SUR-shuf: 15 vs 20.
  **Rejected.**
- Selecting by a surrogate that cannot see the target behaviour only narrows the candidates: 72 distinct laws against
  94 for LED2.
- **What was learned, measured:**
  - The behaviour axes that decide success (gain, step and drift: the sign and shape of the response to the control
    input) cannot be read from the law's symbol statistics and dependency graph by this model.
  - In this grammar they depend on sign propagation through tanh, sq, abs and sin and on the state dynamics.
  - The same "imagine before executing" failure appeared in audio (SYN-1b tr8). In both domains a static structure
    encoder does not predict what the execution does.
- **What follows:**
  1. Absorb a model that represents execution, not symbols. Candidates: Wyrwiński & Krawiec's GNN over the
     program-and-data graph (arXiv 2502.04568), whose node saliency comes from the program's interaction with data;
     or a learned **short-horizon dynamics model** that sees a few simulated steps.
  2. Account for any cheap probe simulation in the budget (simulated steps), so that the comparison stays at equal cost.
