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

## Gemma-4-E4B low-memory training and conversion (12-14 10:45, download approved 12-14 09:21)
- HF `google/gemma-4-E4B-it` (rev 4ecc2ba6, 16.0 GB BF16, sha256 verified).
- **QLoRA trains on the 6 GB GTX 1660 SUPER (fp16):**
  - VRAM 3,304 MiB after load, **peak 4,373 MiB**. Unsloth documents 10 GB for E4B QLoRA (17 GB for LoRA).
  - Our changes in `qlora_train.py`:
    1. The per-layer embedding table (2.82B parameters, 5.6 GB fp16) **computes on CPU** and only the looked-up rows go to the GPU. accelerate's offload hook was copying the whole table to the GPU every forward (5.25 GiB allocation, OOM).
    2. Vision and audio towers dropped for text-only training.
    3. Assistant turn closed by Gemma's chat template.
    4. LoRA only on decoder q/k/v/o/gate/up/down (excluding `*_projection_norm`).
    5. `final_logit_softcapping` (tanh cap) applied inside the chunked CE, same as at inference.
  - Smoke run: 6 sequences of about 2,000 tokens, about 55 s per sequence, loss 1.22 → 0.95.
- **Conversion and serving:** b12977 `convert_lora_to_gguf` → 516 tensors / 69.8 MB. llama-server Q4_0 + LoRA comes up (VRAM 3.9 GB), and obs-edit answers normally.
- So the full **train → convert → serve** path works for the leading base candidate. The next cycle's internalization experiments (WM-3b etc.) run on Gemma.
- Failure F-034: after several CUDA-crashing child processes, the runner's child processes all failed with 0xC0000142 (DLL initialization failed). Restarting the runner (self_update) fixed it.
