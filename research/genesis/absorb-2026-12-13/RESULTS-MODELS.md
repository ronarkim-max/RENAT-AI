# Absorption candidate models: locked V2 measurements (12-13; HF download approved 12-13 17:24)

Paired comparison, family-cluster bootstrap (`scripts/cond_compare.py`). T1c / S-9T are the same-day runs (DIST-T block).

| Model (licence) | T score (valid) | T − T1c [95% CI], McNemar p | D score (valid) | D − T1c [95% CI] | general_v2 |
|---|---|---|---|---|---|
| T1c (Qwen3.5-4B + our LoRA) | 0.271 (14/36) | — | 0.191 (9/36) | — | 0.925 |
| S-9T (DIST-T) | 0.299 (16/36) | +0.028 [−0.054, +0.152] | 0.246 (13/36) | +0.055 [−0.033, +0.178] | 0.917 |
| **Gemma-4-E4B-it Q4_0 (Apache-2.0), base, untrained** | **0.471 (29/36)** | **+0.200 [+0.082, +0.328], p = 0.0003** | 0.263 / 0.241 (16, 15/36) | +0.072 / +0.051 (CI includes 0) | **0.933** |
| Nemotron-3.5-Bolt-E4B Q4_K_M (OpenMDW) | 0.237 (18/36) | −0.034 [−0.201, +0.086] | 0.178 | | |
| Qwen3.5-9B UD-IQ3_XXS (Apache-2.0) | 0.170 (11/36) | −0.101 [−0.241, +0.012] | | | |

- **Gemma-4-E4B is the largest single gain this project has measured:**
  - In T mode (typed harness), valid answers rise 14 → 29/36 and the score 0.271 → 0.471 (1.74×).
  - Also +0.172 [+0.064, +0.281] over S-9T.
  - General knowledge is preserved (0.933).
  - VRAM is 4.0 GB without mmproj.
- In D mode (free form) the gain is not significant, so the typed harness and the stronger base fit each other.
- 9B at IQ3_XXS collapses (consistent with the earlier lesson that low-bit quants fragile for quality). Bolt E4B is not adopted.
- **Decision:**
  - Gemma-4-E4B becomes the leading RENAT base candidate (sequential absorption).
  - Required before the switch: T repeat run (variance), Gemma trainability (QLoRA in 6 GB / LoRA conversion), and redoing the existing adapter assets (T3v3b alignment, etc.).
  - It joins WM-3 as a zero-shot comparison condition too.

## Additional (12-13 19:55)
- Gemma T second run 0.4711. Identical, because greedy decoding is deterministic: reproducible, but no variance information.
- **S-CAUSAL (structure-only causal inference):**

  | Model | graph | map |
  |---|---|---|
  | 4B | 0.562 | 0.831 |
  | 9B | 0.841 | 0.851 |
  | **Gemma-4-E4B** | **0.985 (top10 12/12)** | 0.817 |

  - Gemma chooses the right cause from structure alone.
  - Caveat: 12 items, effectively about 4 independent questions.
- Gemma trainability: HF weights `google/gemma-4-E4B-it` are a single 16.0 GB BF16 file (Apache-2.0, not gated).
  - **The download was blocked by auto mode as outside the approved scope.** It needs separate user approval.
