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

## Structural diagnosis (12-14, per the user's directive: not only "too little training")

| Axis | Measured | Implication |
|---|---|---|
| **Teacher / task feasibility** | 120 random ≤ 3-parameter edits per work: only **45.6%** of the 180 items are solvable at all. Random base rate 3.3%. By intent: brighter 83%, darker 73%, wider 43%, rising 33%, more movement 27%, steadier 13% | The planner's 11.1% is **24% of the ceiling**. Intents about time (movement / steadiness / trend) depend on whether the work has a modulation structure; usually there is no lever. Next metric: success / solvable |
| **Representation** | The training digest (≈ 2,100 characters) did not fit `--seq 1024`, so **only 98 of 289 rows (34%) were used for training** (F-033; `"kept": 98` in the log) | A short-work bias plus a near-empty training set. **Table's Act notation is 4× shorter** (540 vs 2,100 characters) and has an official GBNF |
| **Objective** | One-shot JSON ops. Labels: 76% were the "first" success of random search | Multi-solution averaging (Sun et al. 2021). WM-3b: the **most parsimonious** among all verified successes (fewest parameters, smallest change) |
| **Temporal causality** | The labels are scalar summaries over 3 windows; the model sees only static parameters | Next: closed loop (observe-edit-measure) with measurement feedback, and temporal trend input |
| **Architecture fit** | Numbers as text tokens; graph causality as a linear sequence | The GNN representation must be **fused in latent space** (GNN encoder → language-model soft-token projector, LLaVA/C2C style). Tool calling is not the end state |

WM-3b (running): Act representation + parsimonious labels, 300 new works, students Qwen-4B and Gemma-4-E4B (if QLoRA fits in 6 GB). Test = the same 180 items in Act form (`var/wm3-test-act`), reporting success / solvable.

## Additional baseline: Qwen3.5-4B base with Act input (12-14)
- The same 30 works and 180 intents. Success 1/180 (0.6%), mean normalized gain −0.021.
- Gemma base with Act input reached 4/180, so the Act representation alone gives the base models almost no edit success. This is the comparison point for whether the WM-3b student (trained on Act) actually learned anything.
