# Absorption candidate models: locked V2 measurements (12-13; HF download approved 12-13 17:24)

| Model (licence) | D score | D valid | Pair vs T1c (same day) | Notes |
|---|---|---|---|---|
| T1c (Qwen3.5-4B + our LoRA) | 0.191 | 9/36 | — | |
| S-9T (DIST-T) | 0.246 | 13/36 | +0.055 [−0.033, +0.178] | |
| **Gemma-4-E4B-it Q4_0 (Apache-2.0), base, untrained** | **0.263** | **16/36** | +0.072 [−0.073, +0.220] | VRAM 5.5 GB including mmproj; versus S-9T +0.017 [−0.111, +0.140] |
| Nemotron-3.5-Bolt-E4B Q4_K_M (OpenMDW) | (measuring, 4161–4162) | | | |

- Gemma-4-E4B already exceeds our trained 4B at the base level, but the difference is not significant.
- It matches the "absorb the strongest existing pretrained model first" principle. Next:
  - T mode, a second D run, and forgetting probe.
  - Whether Gemma-4 can be trained with our LoRA (gemma4 conversion and QLoRA support in b12977 / transformers).
  - Switching the RENAT base (sequential absorption, on evidence).
