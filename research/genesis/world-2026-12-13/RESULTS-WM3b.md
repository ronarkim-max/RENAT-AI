# WM-3b results: partial confirmation (12-14 16:20 KST)

Prereg: the WM-3b addendum in PREREG-WM3.md (registered 12-14 12:00, before training).
Deviation from the prereg: `--max-seqs 320` (320 of 765 rows trained, 1 epoch, 40 steps, about 3.8 hours, peak under 4.4 GB).

## Main table: the same 180 items (works 6000–6029, Act input)

| Condition | Success / 180 | On 82 solvable | Mean normalized gain |
|---|---|---|---|
| **Gemma-4-E4B WM-3b student** | **16 (8.9%)** | **19.5%** | 0.908 |
| Gemma base, Act | 4 (2.2%) | 4.9% | −0.183 |
| Qwen3.5-4B base, Act | 1 (0.6%) | — | −0.021 |
| GNN planner, one shot | 20 (11.1%) | 24.4% | 1.016 |
| Random edit | 4 (2.2%) | — | −0.592 |
| Random-120 ceiling | 82 | 100% | — |

- Student vs base: 15 items only the student solved vs 3 only the base solved, McNemar exact **p = 0.0075**.
- Student vs planner: 11 vs 15, p = 0.56 (no difference detected; the student's count is lower).
- Every success falls inside the solvable 82 items.
- **Verdict: partial confirmation.** The student exceeds 3× base (≥ 12) and beats base at p < 0.05, but it is below the planner's 20/180, so the full condition (≥ 20) is not met.

## Regression check (separate axis): failed
- Locked V2 T: **0.409** vs Gemma base 0.471 (**−0.062**; allowance −0.05) → **regression failed.** By tier: T1 0.443, T2 0.377, T3 0.468, T4 0.332.
- general_v2: 0.925 vs 0.933 (−0.8 points) → passes.
- Interpretation: editing-skill LoRA eats into composition (T) ability. This adapter must not be the main model; it should be a task-routed adapter used only for editing.

## Frontier gap (the same Act prompt, single shot, non-locked items, works 6000–6009 = 60 items)
| Condition | Success / 60 |
|---|---|
| WM-3b student (4B-class, local) | 5 |
| Claude Opus (CLI, frontier) | 3 |
| GNN planner | 3 |
| Random | 2 |
| Gemma base | 1 |

- Student vs Opus: 4 vs 2, p = 0.69. **Not significant, so this cannot be called surpassing the frontier.** Opus also performs at only about the planner's level on this task. Under the same input, a single-shot language solution is weak at this task's causal edits, and that applies to the frontier too.
- Opus mean normalized gain 1.409 (vs student 0.908 on all 180 items; differences in item composition make a direct comparison inappropriate).

## Structural finding (post hoc, needs a separate prereg)
- Items solved by student ∪ planner: **31/180**. 11 items were solved only by the student and 15 only by the planner. The neural intuition (student) and the explicit world model (planner) solve different items.
- So the next step is not making either one stronger alone but **fusing them**: the student's proposals as candidates for the planner (or GNN), verified, then chosen. Registered as WM-3c.

## Records
- Outputs: `data/wm3b/`, `data/wm3b-frontier/`, `data/gemma4act/`; per-item successes in `data/wm3b-items.{0..4}.json` (0 student, 1 base, 2 frontier, 3 planner, 4 random); score summary in `data/wm3b-score-all.json`; locked T in `data/wm3b-benchT.json`.
- Scoring code: `wm3_build.py score` (per-item output via `WM3_ITEMS`; works not covered by a condition are left out of the denominator).

## Generalization on the new independent holdout (works 8000–8029, 180 items, 12-14 19:50)
| Condition | Success / 180 | Mean normalized gain |
|---|---|---|
| **WM-3b student** | **11** | 0.425 |
| Gemma base (Act) | 1 | −0.734 |
| GNN planner (one shot) | 13 | 0.782 |
| Random | 5 | −0.778 |
- Student vs base: 10:0, **p = 0.002**, so the edit skill generalizes to new works. Student vs planner: 9:11, p = 0.82.
- Student ∪ planner = 22/180, oracle upper bound. Same pattern as on the original set: below the planner but complementary.
- Absolute performance dropped on both sets: student 16 → 11, planner 20 → 13. This holdout is harder (ceiling 78 vs 82).
