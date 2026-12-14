# REC-1 results: rejected under the prereg — yet the experience data itself beat the planner and the LLM student (12-14 21:20)

## Holdout (works 8000–8029, 180 items, rendered and judged in Table)
| Method | Top-1 single shot | Top-4 render-verify | Parameters | Inference (30 works) |
|---|---|---|---|---|
| **R recursive GNN** (T=8, shared block) | **25** | 46 | 347K | 0.15 s |
| F non-recursive (8 layers) | 23 | **49** | 1.96M | 0.17 s |
| **B2 prior** (module.param × bin success rate) | 24 | 48 | (table) | 0.008 s |
| B1 ExtraTrees | 16 | 41 | — | 11 s |
| B0 random | 5 | 17 | — | — |
| GNN planner (one shot, KEY) | 13 | — | — | — |
| Gemma-4-E4B WM-3b student (LLM 4B) | 11 | — | 4B + LoRA | — |
| Gemma base | 1 | — | 4B | — |
| Ceiling (random-120) | 78 | | | |

- McNemar tests:
  - R vs planner: 19:7, p = 0.029.
  - R vs LLM student: 20:6, p = 0.009.
  - B2 vs planner: 17:6, p = 0.035.
  - **R vs B2: 8:7, p = 1.0.**
  - R vs F: 10:8, p = 0.81.
  - R vs B1: 13:4, p = 0.049.
- **Prereg verdict: rejected.** R is not better than the B2 heuristic, so the network adds nothing beyond the heuristic. The recursion effect is also unconfirmed: R vs F is +2 items, below the +3 required.

## What was confirmed (the important part)
1. **Hindsight experience is the decisive factor.**
   - 600 new works × 24 single-parameter edits (14,036 renders, about 2 CPU hours), each relabeled for all 6 intents.
   - Even a structure-free frequency table (B2) learned from this beats the GNN planner (13), which was built with 2,000 works and a world model, and the 4B LLM student trained with GPU QLoRA (11), at 1/100,000 of the cost. The LLM's 3.8 GPU hours of training and 4B parameters lost to the information in the data.
2. **This benchmark does not need graph reasoning.**
   - "Which parameter of which module moves which feature" (B2) explains most of the solvable gains.
   - So WM-3-type single-edit tasks cannot tell reasoning architectures apart (recursive / non-recursive / LLM). To make graph-native recursion pay, the tasks must require **context dependence** (the same parameter has different effects depending on topology), **multi-step / combined edits**, and **conflicting constraints**.
3. **Cost and Pareto:** R is 347K parameters with 5 ms inference per work, top-1 25/180. The Gemma student is 4B with about 10 s per work, 11/180. Same task, same holdout: a 11,500× smaller network performs 2.3× better. This is a gain from the experience data, not the result of recursive structure.

## Next decisions
- **REC-2 (harder tasks):** context-dependent, multi-edit, conflicting-constraint tasks where B2 is structurally weak (preregister B2 failure first). Rerun the R/F/B2 comparison there.
- **Absorb hindsight experience into the whole system:** retrain the LLM student and GNN with the same hindsight data; distill B2/R as priors into the planner's search start (PriorZero root prior).
- Note: R's training time is distorted by CPU over-subscription during concurrent runs (3,095 s); F trained alone takes 325 s. Clean timing to be remeasured.

## Addendum: RP (neural residual over the prior), same 500 works (REC-1b first point, 12-14 21:55)
- Holdout top-1 **28/180** (best so far), top-4 48. RP vs B2: 8:4, p = 0.39 (not significant). Best validation came at epoch 0 (val 0.444), so this is effectively a prior-dominant model.
- Trains in 9 s/epoch single-threaded and 264 s for 30 epochs. 347K parameters + prior table.
