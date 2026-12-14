# REC-2 results: goal-conditioned graph intelligence confirmed (12-14 22:50)

Task: given the holdout work graph + base observation + goal (target values for 2 features, state-dependent), produce one parameter edit. 114 goals (works 8000–8029; hidden edits are not stored; test file sha256 f6886cf8…).
Training: 500 works (9000–9499) with HER goal relabeling. Validation 9500–9599.

| Method | Top-1 | Top-4 render-verify | Parameters | Inference (114 goals) |
|---|---|---|---|---|
| **G-R recursive GNN** (T=8, shared block) | **44 (38.6%)** | **66** | 442K | 0.87 s |
| G-F non-recursive (8 layers) | 39 | 62 | 2.40M | 0.73 s |
| B-dir (average-effect table of module.param × bin; the strongest heuristic) | 27 | 61 | table | 0.03 s |
| Random | 21 | 52 | — | — |

- McNemar tests:
  - **G-R vs B-dir: 28:11, p = 0.0095**.
  - G-F vs B-dir: 22:10, p = 0.050.
  - G-R vs random: 27:4, p = 3e-5.
  - G-R vs G-F: 12:7, p = 0.36.
- **Prereg verdict:**
  - **"Goal-conditioned graph intelligence confirmed"** (G-R > B-dir, p < 0.05).
  - Recursion effect (G-R > G-F, p < 0.05) **unconfirmed.** G-R is ahead with 5.4× fewer parameters (+5 items), but not significant.
- **Meaning:**
  - Unlike REC-1 (static intents, where the prior was enough), when the goal depends on the work's current state a network that reads graph + observation + goal **clearly beats the average-effect heuristic** (+63% top-1).
  - This is the first verified case in this project of a non-LLM micro graph network outperforming the strongest symbolic baseline on the holdout.
  - It used only 500 works of hindsight experience; data scaling (REC-1b data generation in progress) comes next.
- Cost: training 1,048 s single-threaded (CPU, shared with other jobs), 0.44M parameters, 7.6 ms inference per goal.
- Limits:
  - Single-parameter edits only; goals were reachable with one edit, and the hidden edits came from the same edit distribution (fixed bins).
  - Not compared with LLMs or the frontier on these goal tasks.
- **Next:**
  1. Data scaling: rerun with 2,000+ works.
  2. REC-3: multi-edit and sequential (observe → re-edit) loops; the system adds render-verify and iterative revision.
  3. Run frontier and LLM students on the same goals: same tools and same budget (D/T-separated comparison).

## Language models and the frontier on the same goals (single-shot neural network comparison, 12-14 23:50)
Same 114 goals and the same information: the work as Act text + measured values + targets, versus the graph + measured values + targets. One edit, no tools, single shot.
| Model | Success | Size |
|---|---|---|
| **G-R (graph micro-network)** | **44/114** | 0.44M |
| Gemma-4-E4B base | 32/114 | 4B |
| WM-3b student (λ=0.5) | 27/114 | 4B + LoRA |
| Random | 21/114 | — |
| Claude Opus (frontier, 13 works / 63 goals) | 15/63 | — |
| G-R on the same 63 | 23/63 | |
- G-R vs Gemma base: 21:9, **p = 0.043**. G-R vs WM-3b student: 26:9, **p = 0.006**. G-R vs Opus (63 goals): 13:5, p = 0.096 (not yet significant; the remaining 13 works are queued as PC 4802z).
- Comparison type:
  - This is **not** a locked D/T measurement. It is a non-locked, same-information, single-shot, no-tools comparison (the neural network alone).
  - The frontier and the LLMs get the work as Act text; G-R gets it as a graph (equivalent information).
- Interpretation:
  - On a state-dependent target-edit task, a 0.44M graph network beats the 4B LLM base (+38%) and is ahead of the frontier on the subset (not significant).
  - The WM-3b editing student did worse than the base on this task (27 < 32): its single-intent edit training does not transfer to target-value tasks.
- **Data scaling (REC-2 scale):** G-R trained on 1,308 works (12 epochs) scored 41/114 vs 44 at 500 works (p = 0.65). **No scaling gain** at this point; the bottleneck lies somewhere other than data volume (single-edit goals and bin discretization; the ceiling of top-4 66/114).

## Frontier comparison complete (all 114 goals, 26 works, 12-15 01:55)
| | Success / 114 |
|---|---|
| LOCAL (per-parameter neural, 0.44M) | 46 |
| G-R | 44 |
| Gemma-4-E4B base | 32 |
| **Claude Opus (frontier, CLI, single shot)** | **28** |
| WM-3b student λ=0.5 | 27 |
| Random | 21 |
- **Item-level McNemar:** G-R vs Opus 27:11, **p = 0.014**; LOCAL vs Opus 29:11, **p = 0.006**; Opus vs Gemma 12:16, p = 0.57.
- **Work-level (cluster) sign test, 26 works:** G-R > Opus in 10 works, < in 5, = in 11 (p = 0.30); LOCAL 11:3 (p = 0.057). **Not significant at the work level.**
- **Honest summary:**
  - On this narrow task (the same information, a single-parameter edit, a single shot, no tools), the 0.44M micro-network beats the frontier at the item level, but the work-level statistic is not significant.
  - The frontier performs at the level of a 4B LLM (28 vs 32) and only slightly above random (21) on this task. Language-based single-shot inference is weak at precise numeric-causal sound editing.
  - **Not a claim of frontier transcendence:** a narrow task, a single parameter, no tools, one domain. The work-level statistic did not pass, and the system-level comparison with tools (render-verify loops) has not been done.
