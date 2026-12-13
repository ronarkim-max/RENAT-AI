# WM-3 results (12-13 23:20): internalizing world-model search into the 4B policy — rejected (first attempt)

Test set: 30 unseen procedural works × 6 intents = 180 items. Each answer is scored by one Table render. Policies answer one shot via the allowlisted `obs-edit` subcommand.

| Condition | Successes / 180 | Success rate | Mean normalized gain |
|---|---|---|---|
| Random single edit | 4 | 2.2% | −0.59 |
| Qwen3.5-4B base | 1 | 0.6% | +0.27 |
| Gemma-4-E4B base | 3 | 1.7% | −0.13 |
| **WM-3 student (4B + LoRA, 289 render-verified rows)** | 3 | 1.7% | −0.39 |
| GNN planner (teacher, one shot) | **20** | **11.1%** | +1.02 |

- **Pre-registered verdict: rejected.** Student 3 vs base 1 is not significant, and far below 70% of the planner.
- Cause, from the measurements:
  1. **Undertrained:** 289 rows, 1 epoch, accum 8 gives few optimizer steps; loss only 0.79 → 0.69. 7 of 180 answers were identical to the base model.
  2. **Teacher label nature:** 76% of successful labels (220/289) came from the random-search pool. These are per-work lucky hits, not a learnable rule (intent → causal structure → parameter).
  3. Even direct language-model answers without the planner sit at chance (0.6–2.2%). One-shot causal editing from a digest is a hard task.
- Confirmed:
  - The world model's own choice (the planner) succeeds **5–18× more often** than any language model, at 11.1%.
  - So for now **the causal knowledge lives in the world model and search, not in the language model.**
- Next design (opportunity cost):
  - (a) Use only labels from planner/world-model structural picks, and represent the reason (which node changes what) in the text label, i.e. rationale distillation.
  - (b) Amortized / differentiable policy: train a small RENAT policy network through the GNN.
  - (c) Base switch to Gemma-4-E4B (needs the HF weights download approved).
  - (d) In the meantime, call the world model as a tool (a native RENAT layer), not as permanent patching. Keep the internalization measurements repeating.
