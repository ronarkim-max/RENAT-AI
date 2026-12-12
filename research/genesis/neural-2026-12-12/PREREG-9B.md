# Pre-registration: Qwen3.5-9B base vs 4B (written 12-12 16:58, before any 9B measurement)

## Question
Does a stronger open-weight base, with no training, beat the existing 4B base plus the trained 4B adapters on RENAT's real tasks, within the PC budget?

## Conditions (same harness, server settings and seeds)
- **4B-base:** Qwen3.5-4B Q4_K_M. Use the same-day re-measured value as the baseline (lesson from the 12-11 score-aggregation gap).
- **4B-best:** the best existing adapter per task: T1c+T on Bench, T3v3 on law-eval.
- **9B-base:** Qwen3.5-9B Q4_K_M, quantized with this project's imatrix from calib.txt. ngl is chosen to fit 6 GB; the GPU/CPU layer split is recorded.

## Measurements (all local; locked material is never sent outside)
1. **Locked Bench V2, D and T modes** (36 cases, grader 8030a273, compile.py and bench.py unchanged): valid count and quality.
2. **law-eval v3** (grammar-constrained): passes and distinct passing laws.
3. **obs-edit G2** wiring tasks F/G3/G4/F4: success out of 10 each.
4. **A2 art critic:** the same messages as round 1 (`round1-msgs.json` with the typed schema); measure the rate of valid edits and errors misreading sensory values.
5. **Speed and resources:** tok/s (prompt and generation), VRAM, RAM, and seconds per call.

## Decision rules (fixed in advance)
- **Adopt the base:** if 9B-base beats 4B-best on Bench T quality by ≥ +0.05 with a paired bootstrap 95% CI excluding 0, and generation is ≥ 4 tok/s, then 9B becomes the default base.
  - T3v3b (4B self-training, about 5.5 h) is cancelled.
  - Later adapter or distillation work moves to the 9B base.
- **Keep both:** if 9B wins on quality but generation is < 4 tok/s, run 9B as the planner/critic and 4B as the fast executor (a two-tier setup).
- **Not adopted:** if 9B-base does not beat 4B-best, run T3v3b as planned. The 9B cost and result are recorded as a failure (falsification).
- Law-eval distinct passes and the critic misreading rate are secondary. They are reported but do not decide adoption.

## Exclusions
- No evaluation cases, answers or references in training or prompts.
- No external transfer and no evaluation-criteria changes.
