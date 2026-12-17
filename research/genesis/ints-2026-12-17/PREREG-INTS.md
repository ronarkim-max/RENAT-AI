# PREREG INT-S: scale vs internalised experience, Kaggle T4

**FINAL 12-18 06:50 KST**, finalised after INT-1 (NOT MET, L0 0.059, F-055) and INT-2 (F-056), before any INT-S number. Drafted 12-17 ~21:30 KST while INT-1 (`ronarkim/renat-int1-full`) was running, before any INT-1 full or
INT-S number. **Finalise after INT-1's result and before running.** Items marked [FIX] are decided then (and the
smoke-based rule below). No tuning on dev_new hits.

## Question
Does a much larger pretrained LLM, without our fine-tuning and given in-context examples only, write whole 2-state ODE
laws for unseen 6-attribute targets as well as INT-1's L0? L0 is Qwen2.5-0.5B with LoRA that internalised RENAT's
law-search experience. This is the frontier-style "scale + prompting vs internalised experience" control we can run on
free compute.

## Models (official Kaggle, internet off, attached via `model_sources`)
- **Under test:** `qwen-lm/qwen2.5/transformers/3b-instruct/1`. This is the largest Qwen2.5 that fits ONE T4 in fp16
  with batched generation. bitsandbytes is not in the image, so no 4/8-bit.
  - Memory [estimate]: weights 3.09 B × 2 B ≈ 6.2 GB.
  - KV cache: 36 layers × 2 KV heads × 128 dims × 2 (K,V) × 2 B ≈ 36.9 KB per token.
  - One search chunk is 25 sequences × (≈2.4k prompt + 200 new tokens) ≈ 2.4 GB. Generation groups 2 searches, so
    ≈ 4.9 GB.
  - Peak ≈ 11–12 GB of 15 GB. Smoke measures the actual peak VRAM.
- **Read only:** `qwen-lm/qwen2.5/transformers/0.5b-instruct/1`, for `generation_config.json`. INT-1 passed only
  temperature 1.0 and top_p 1.0, so `top_k` and `repetition_penalty` came from that file. INT-S copies them (logged as
  `gen05`).
- **Not built: 7b-instruct.** fp16 is ≈ 15.2 GB, so it does not fit one T4.
  - It would need the T4 x2 shape. The kernel supports this: `device_map="auto"`, and the log shows 2 cards.
  - Its `machine_shape` string is unverified.
  - At this protocol it would need ≈ 2.3× the 3B time, which does not fit 11.5 h.
- **Verify when pushing:** both handles exist under these variation names.

## Arms (identical protocol and seeds to INT-1; no training)
- **Data:** the existing private dataset `ronarkim/renat-int1`, unchanged. No new upload. Uses dev_new (105 unseen
  combinations), the 25,186 training pairs, and the same simulator and parity check (≥ 0.97 on 200 training laws).
- **Search rules:** budget 100 executions per search, chunks of 25, temperature 1.0, top_p 1.0. top_k and penalty as
  INT-1 effectively used. Every sample counts. A hit means all 6 attributes match.
- **Reused INT-1 code:** `int1_kernel.py` is imported unchanged. Its source is embedded by the builder, sha256
  `7eb05a7b…1382a8`. Reused functions: `_exec`/pool, `run_search`, `summarize`, `setup`.
- **Shared prompt format:** a chat template with the system line plus a grammar description of the law language. It
  covers the update rule, the one-line text form, the operators, the acceptance checks and the 6 attributes with their
  values. The assistant turn is prefilled with `scale=`. The law is the first line of `scale=` + completion.
- **FS-k** (k = 16):
  - Examples are INT-1 training pairs in INT-1's text form (`target: …` / `law: …`).
  - They come from training combinations ranked by Hamming agreement with the target, as in INT-1 arm R. The best
    agreement level comes first; lower levels are added only if fewer than 16 laws are available. Best agreement on
    dev_new is 5/6 for 91 combinations and 4/6 for 14.
  - Draws are fresh per chunk, keyed by (target, search seed, samples done).
  - Prompt length [estimate, local Qwen3.5 tokenizer, not Qwen2.5]: mean 2,428 tokens, max 2,664. Zero-shot: 432.
- **FS-0:** grammar only (lower bound).
- **Generation:** one prefill per prompt, with the KV cache repeated ×25. The prompt is identical within a chunk.
  - CPU dry run: identical to plain `generate` (greedy, left-padded mixed lengths).
  - If the image's transformers API differs, it falls back to plain generate. The fallback is logged.
- **Pass order** (one arm × one search seed over all 105 combinations): FS-k s0, s1, s2, then FS-0 s0, s1, s2.
  - If the measured throughput says a pass cannot finish before the self-deadline (12 h − 30 min), it is skipped
    rather than truncated.
  - A checkpoint (`rows.jsonl`, `ints.json`) is written after every pass.
- **Logged:** ENV (GPU, T4 cards visible/used, precision FP16, torch/transformers, model dir, gen05, int1 sha); per
  pass seconds, samples/s, peak VRAM, used hours; total used hours.

## Run-time estimate (estimate, not measured)
- **Basis:** INT-1 smoke, where 0.5B made ≈ 240 samples in 46 s (5.2/s). 3B is assumed 4–6× slower, so ≈ 0.87–1.3/s.
  - The shared prefix removes most of the 2.4k-token prefill cost.
  - Long-context decode adds ≈ +35% KV reads.
  - A bandwidth-based estimate is higher, ≈ 3–4/s. Smoke decides.
- **Per pass:** ≤ 10,500 samples, so 2.2–3.4 h at 0.87–1.3/s.
- **In 11.5 h:** the three FS-k passes complete if the rate is ≥ 0.78/s (≈ 10.2 h at 0.87/s). FS-0 runs only with the
  remaining time.
  - At ≥ 1.3/s: FS-k plus 1–2 FS-0 passes.
  - At ≥ 3/s: everything, ≈ 6 h.
- **Hence 3 search seeds (sseed 0–2),** matched against INT-1 L0 rows with sseed 0–2, not 5.
- **Smoke** (`renat-ints-smoke`): 4 combinations × 1 seed × budget 50 × {FS-k, FS-0, FS-k-nopen}, ≤ 600 samples.
  Expected ≈ 15–20 min, ≈ 0.3 T4-h.
- **Full:** ≤ 11.5 T4-h out of the shared weekly quota. Check `kaggle quota` first.

## Smoke-based rule (format only, decided now)
- HF `repetition_penalty` (0.5B config: confirmed 1.1, with top_k 20, from generation_config.json sha256 e558847a… in the INT-2 SAMPLER log) penalises every token in the prompt.
  - With 16 in-context laws this penalises the law alphabet itself (digits, parentheses, operator names). That is a
    confound against FS-k that L0's ~30-token prompt does not have.
- Smoke runs FS-k-nopen (penalty 1.0) as a diagnostic.
- **Rule:** if smoke FS-k parse rate < 0.5 AND FS-k-nopen parse rate ≥ FS-k parse rate + 0.2, the full run uses
  penalty 1.0 for both FS arms (`build_ints.py --penalty 1.0`). Otherwise it uses the matched penalty.
- Only parse rates (format) are used, never hits. The choice is recorded before the full run.

## Primary (decided now)
- **L0 ≥ FS-k(3B).** The test is a one-sided paired sign-flip permutation over the 105 combinations (per-combination
  hit fraction, H1: L0 > FS-k), p < 0.05, with 20,000 permutations, seed 0.
- It uses the search seeds where FS-k has complete passes, matched to INT-1 L0 rows with the same sseed.
- Offline: `python scripts/kaggle/ints_kernel.py compare <int1 rows.jsonl> <ints rows.jsonl>`. This also reports the
  reverse test (FS-k > L0).
- **Reading:**
  - L0 significantly > FS-k: internalised experience beats 6× scale with in-context experience.
  - Neither direction significant: inconclusive at this size.
  - FS-k significantly > L0: scale + prompting wins, and INT-2/L1 must beat FS-k, not just L0.

## Also reported
- **Per arm:** hit rate, combinations ever hit, mean simulations.
- **Rates per sample:** parse rate and valid rate.
- **Novelty:** hit laws not in the 25,186 training pairs.
- **Cost:** GPU-hours (T4-h × cards) per hit. INT-1 L0's figure comes from its L0 seconds plus its training time,
  shown both with and without training.
- **Other comparisons:** FS-k vs FS-0 (same permutation test), and E1 references on the same protocol (A 0.2286,
  A0 0.1524, B 0.0914, C 0.0743, 5 seeds; descriptive only, different seeds).

## Failure handling
- One retry is allowed for an infrastructure or code bug only (before any FS-k number).
- A wrong model handle or an OOM in smoke counts as infrastructure. On OOM, gen_group goes to 1; this does not change
  the protocol.
- No changes after seeing FS-k hits.

## Built and checked (12-17)
- **Files:** `scripts/kaggle/ints_kernel.py` and `scripts/kaggle/build_ints.py`. The builder writes
  `k-smoke`/`k-full` (`ronarkim/renat-ints-{smoke,full}`): private, internet off, `NvidiaTeslaT4`, dataset
  `ronarkim/renat-int1`, and both models.
- **Not pushed, nothing uploaded.**
- **CPU dry run** (`INTS_MODE=dry INTS_LOCAL=1`: tiny random Qwen2, local Qwen3.5 tokenizer, local genesis + Rust
  simulator, 1 worker, nice 19): finished in 50 s.
  - Parity 1.0 (20 laws).
  - Shared-prefix generation equals plain: True.
  - FS-k and FS-0 passes complete through INT-1's run_search, execution pool and summarize. Parse rate 0, as expected
    for a random model.
  - Checkpoints written.
  - The `compare` path was exercised on synthetic rows.
  - The embedded-source import was checked from the built kernel (same sha256).

## Finalisation note (12-18 06:50)
- The primary, the smoke rule and the arms are unchanged from the draft (commit 23b0caf).
- INT-1 L0 rows for the comparison: `var/int1/full/rows.jsonl` (L0, sseeds 0-4).
- Quota before smoke: about 24 T4-h remaining (kaggle quota, 12-18 06:50).

## Smoke result and the pre-specified format rule (12-18 07:10, before the full run)
- Kernel renat-ints-smoke: 4 combos × 1 seed. Hit rates are not used.
- Parse rates: FS-k 0.605, FS-k-nopen 0.770, FS-0 0.005.
- The rule needs FS-k parse < 0.5 AND nopen ≥ FS-k + 0.2. FS-k is 0.605, so the rule does not trigger and the full run keeps the matched penalty (1.1).
- Measured: 0.65 samples/s on the 3B model, peak 12.0 GB of the T4.
- One FS-k pass is about 4.5 h, so within 11.5 h only about 2 FS-k seeds complete. The primary uses the complete passes, as pre-specified.
- Full run pushed 07:10 (renat-ints-full).

## Full v1 OOM and retry (12-18 08:05)
- renat-ints-full v1 ran out of GPU memory at 2,919 s, during the first FS-k pass and before any FS-k number. The shared-prefix generation tried to allocate 930 MiB with 692 MiB free.
- The pre-specified failure rule applies (one infrastructure retry before any FS-k number; on OOM gen_group → 1). Full v2 is pushed with gen_group 1. Nothing else changes.
