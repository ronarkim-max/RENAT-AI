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
