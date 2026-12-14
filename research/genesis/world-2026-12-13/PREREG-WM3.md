# WM-3 pre-registration: internalizing world-model planning into the RENAT policy network (12-13 18:00, before measurement)

## Why
- User directive (12-13 17:24): do not settle for permanently patching a weak network with external algorithms. Internalize what the world model and search find (knowledge, judgement, causality) into the network itself.
- External evidence:
  - Expert iteration / AlphaZero-style search distillation (search = policy improvement, SFT = distillation).
  - MCTS + ORPO internalization in creative generation (2025).
  - Amortized synthesis through a differentiable surrogate (NeurIPS 2021) as the follow-up variant.

## Procedure (`scripts/wm3_build.py`)
1. **Teacher data:**
   - On fresh procedural works (seeds 5000–5149 (reduced from 5000–5399 at 19:20 for compute; before any training), disjoint from WM-2 training and test), the WM-2 graph world model plans an edit for each of 6 natural-language intents: more / less level movement, brighter / darker, wider, rising brightness, each with a level constraint.
   - Teacher = render-verified search: 24 random ≤ 3-parameter edits shared across intents + 2 GNN picks per intent, all rendered; the best verified success per intent becomes the label (amended 18:30 before any training: GNN-only picks succeeded 1/12 in a 2-work pilot because level constraints failed).
   - Only verified successes become SFT rows: (work digest + intent → ops).
   - Success = constraint met and gain ≥ threshold: level movement 1 dB, brightness 150 Hz, width 0.02, rising brightness 0.1 oct.
2. **Student:** QLoRA on Qwen3.5-4B starting from the base (to avoid mixing with T1c alignment), with the 3761 recipe.
3. **Test:**
   - 30 unseen works (seeds 6000–6029) × 6 intents = 180 items.
   - The policy answers one shot through the allowlisted `obs-edit` subcommand (condition G, digest).
   - Each answer is scored by one Table render.

## Comparisons (same items)
- Base 4B (same prompt).
- Student (WM-3).
- Planner itself (GNN, one render).
- Random single edit.

## Verdict (fixed now)
- **Internalization confirmed:** student success rate ≥ 2× base **and** ≥ 70% of the planner's success rate, with paired McNemar p < 0.05 against base.
- **Partial:** student beats base (p < 0.05) but is < 70% of the planner.
- **Rejected:** student ≤ base.

## Integrity
- No locked evaluation material is used.
- Teacher labels are verified by the Table only.
- The student's weights are RENAT-trained; the planner is RENAT's own GNN.

## WM-3b addendum (12-14 12:00, registered before training)
- Changes, each tied to a diagnosed cause:
  1. Representation: Table Act text, 4× shorter than the digest; data loss is now checked against the dry-run kept count.
  2. Teacher: 48 random + 12 GNN renders per work; item success 42.5%, near the ceiling of 45.6%.
  3. Labels: the most **parsimonious** of all verified successes. 765 rows: 55% single-parameter, 30% two-parameter, 15% three-parameter.
  4. Student base: Gemma-4-E4B (QLoRA on 6 GB, CPU per-layer embeddings), 1 epoch.
- Same 180 test items (works 6000–6029), Act input.
- Metrics:
  - Success / 180, **success / 82 solvable items** (from the ceiling analysis), mean normalized gain.
  - Forgetting (general_v2) and locked V2 T for the regression check.
- Comparisons:

  | Condition | Success / 180 | On 82 solvable |
  |---|---|---|
  | Gemma base, Act | 4 (2.2%) | 4.9% |
  | Gemma base, digest | 3 | — |
  | GNN planner, one shot | 20 | — |
  | Random-120 ceiling | — | 82 |

- **Verdict:**
  - **Internalization confirmed:** student ≥ 3× base (≥ 12/180) **and** ≥ the planner's 20/180, McNemar p < 0.05 against base.
  - **Partial:** beats base at p < 0.05 but is below the planner.
  - **Rejected:** otherwise.
- **Separate axis:** locked V2 T must not drop more than 0.05 from Gemma base 0.471, and general_v2 must not drop more than 5 points.

## WM-3c addendum (12-14 16:25, before measurement): student + planner fusion
- Candidates: the WM-3b student's single-shot proposal and the GNN planner's top-1, 2 candidates per item. Choice: of the 2 candidates, the one with the higher predicted gain from the **per-work WM-1b map** (a model refit for each work from base-work renders only; target answers and KEY are not used).
- Comparison: planner alone 20/180. **Adopted** if ≥ 26/180 and McNemar p < 0.05 against the planner. **Upper bound reference** (oracle selection, not a claim): 31/180.
- Risk: picking the wrong one of the 2 can make it worse than either alone. That is also recorded as is.

## WM-3d addendum (12-14 18:55, before measurement): student ↔ world model co-learning (expert iteration, PriorZero-style)
- Absorbed: PriorZero (an LLM prior into world-model planning, with the world model's planning supervising the LLM in alternation), AlphaZero/ExIt, DAgger.
- Round 1:
  1. The WM-3b student proposes a single shot (greedy) for every training item (works 7000–7299 × 6 intents).
  2. Render-verify every proposal in the sandbox.
     - **Successes** go into the data as the student's own verified answers.
     - **Failures** are relabeled with the world-model search result from the **state the student proposed** (DAgger). Search budget: 48 random + 12 GNN, as in WM-3b. Unrecoverable items are dropped.
  3. Retrain on the new data (from the base, the same 320 rows plus up to 320 new rows).
- Test: the new holdout (8000–8029) is primary, the original 180 items secondary.
- Verdict: **adopted** if WM-3d > WM-3b on the holdout with McNemar p < 0.05. The regression check uses the same allowances (T −0.05, general_v2 −5 points).
- Infrastructure: student proposals come from the PC runner obs-edit jobs; rendering and labeling run in the sandbox.
