# DIST-T results (12-13 17:45): 9B+T teacher distillation — teacher absorption confirmed, harness internalization not confirmed

Setup:
- rft-select (threshold 0.5, 2 per case), trimmed to equal N = 41 (seed 0).
- Students trained from T1c with the 3761 recipe (1 epoch).
- Locked V2 D/T run on the same day; T1c run in the same block for pairing.
- `scripts/cond_compare.py`: paired comparison, family-cluster bootstrap.

| Mode | T1c | S-4T | S-9T | S-9T − S-4T [95% CI] | S-9T − T1c [95% CI] |
|---|---|---|---|---|---|
| D | 0.191 (9/36 valid) | 0.159 (8/36) | **0.246 (13/36)** | **+0.087 [+0.023, +0.164]** | +0.055 [−0.033, +0.178] |
| T | 0.271 (14/36) | 0.239 (13/36) | **0.299 (16/36)** | +0.060 [+0.002, +0.138] | +0.028 [−0.054, +0.152] |

Forgetting (general_v2, 120 items): T1c 0.925 → S-9T 0.917 (−0.8 points).

- **Pre-registered verdict:**
  - **Teacher absorption confirmed:** S-9T beats S-4T on D by +0.087 with a CI excluding 0, and forgetting is ≤ 5 points. With only 41 rows, 9B teacher outputs carry knowledge into the 4B that the 4B's own outputs do not.
  - **Harness internalization not confirmed** (vs T1c, the CI includes 0).
- Decision:
  - S-9T is a candidate. T3v3b stays the current default until the merge and quantization path is measured.
  - The next lever is not more of this narrow distillation. Under the user's 12-13 17:24 directive, resources go to the world model → policy internalization track (WM-2/WM-3) and multi-media creative tasks.
