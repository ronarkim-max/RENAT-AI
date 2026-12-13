# DIST-T pre-registration: internalize "9B teacher + typed harness" outputs into 4B weights (12-13 06:30, before measurement)

## Why (evidence)
- 9B QLoRA on 6 GB is impractical (about 20 h/epoch). So on this PC the 9B is a teacher and generator.
- The 9B gain (+0.10 vs 4B base on T) and the training gain are of similar size. Same-format self SFT on 4B hit the diversity limit (T3v3b).
- On the same task, the typed harness (T) makes 13–18/36 plans valid. That is a system gain outside the weights.
- **Goal:** push the 9B+T system output into the 4B student's weights, so it produces valid plans without the harness (D condition). Standard rejection-sampling distillation (teacher samples → oracle filter → SFT); the shared recipe is reused.

## Data (no locked material)
- Cases: dev cases, `rft.dev_cases()` train-only, 84. Disjoint from locked V2 by 4-gram and by principle×media (`check_disjoint`).
- Teacher: 9B Q4_K_M + `rft-sample --typed`, k=4, temperature 0.8.
- Control: 4B base + `--typed` in the same setup. This separates teacher strength from internalizing the harness.
- Selection: `rft-select --threshold 0.5 --per-case 2` (oracle grade, the existing T1 recipe). The two data sets are trimmed to the **same count** (smaller N, seed 0).

## Students (same steps and hyperparameters)
- Both start from T1c (the current best adapter) and add 1 epoch: lr 1e-4, accum 8, same as the existing T1c recipe.
  - **S-9T:** 9B+T data.
  - **S-4T:** 4B+T data (control).

## Measurement (locked V2, grader 8030a273 unchanged, local, no external transfer)
- D (no harness) and T, plus forgetting probe v1/v2, plus held-out families (`rft-eval`, existing).

## Verdict (fixed in advance)
- **Teacher absorption confirmed:**
  - S-9T beats S-4T on D by ≥ +0.05 with a paired bootstrap CI that excludes 0.
  - Forgetting v2 drop ≤ 5 points.
- **Harness internalization confirmed:** S-9T or S-4T beats T1c on D by ≥ +0.05 with a CI that excludes 0.
- **If neither holds:** record that small-scale distillation (≤168 examples) gives no gain. Next candidates are larger scale (more dev cases, k=8) or another teacher (a stronger open model).
- Report D, T, valid rate and quality-given-valid separately.

## Execution note (12-13 10:50, before training)
- 9B sampling 4023 stopped at the runner's 2 h limit: 183 rows (45 complete cases).
- Partial comparison on those 45 cases:
  - 9B+T: valid 78/180, 51 samples ≥ 0.5, across 22 cases, mean 0.264.
  - 4B+T: valid 62/180, 33 samples ≥ 0.5, across 18 cases, mean 0.180.
- The remaining 39 cases are being sampled in two parts (4041–4042), each under the limit. Data selection and training follow the original rules once all 84 cases are in (no protocol change).
