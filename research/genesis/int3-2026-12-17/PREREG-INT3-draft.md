# PREREG INT-3 (DRAFT): test-time hindsight self-improvement on unseen law targets, Kaggle T4

**DRAFT. Not run. Code prepared 12-17 (not pushed): see "Implementation" at the end.** Written 12-17 KST, before any INT-1 full, INT-2 full or INT-S number. It must be finalised
after INT-1's result and before any INT-3 run. Items marked [FIX] are decided then. No tuning on dev_new hits.

## Why, and what is absorbed
- INT-1 internalises experience only from **training** combinations; L1 self-improves on training prompts only.
- The measured bottleneck is the unseen-combination hit rate: E1 A 0.2286 on dev_new; B 0.091, C 0.074.
- The external evidence says the larger lever is learning **at test time** from the system's own attempts on the
  new targets, with hindsight relabelling and no ground truth:
  - **SOAR** (arXiv 2507.14172, MIT code github.com/flowersteam/SOAR). After 4 training iterations, 2 test-time
    iterations select by execution and relabel in hindsight. Only the sampler is fine-tuned at test time.
    - The paper reports about +5 % on ARC-test from the test-time iterations alone.
    - ARC-test (SOAR-6k): 36.25 % for Qwen-2.5-Coder-7B, against 14.25 % for plain Sample&Refine at the same budget.
  - **TTT for few-shot learning** (Akyürek et al., arXiv 2411.07279): temporary parameter updates at inference.
    Reports up to 6× the accuracy of fine-tuned baselines on ARC (53.0 % public validation, 8B LM).
  - **ThetaEvolve** (arXiv 2511.23473, code github.com/ypwang61/ThetaEvolve): test-time RL inside an evolutionary
    loop with an 8B open model. Reports that test-time learning beats inference-only baselines.
    - We take the claim to test, not the RL. A test-time LoRA step is the T4-sized version.
- **RENAT's advantage over ARC here:** hindsight is exact. The simulator labels every executed law with the
  6-attribute combination it really achieved, so there is no majority vote and no label noise.
- **What is new and therefore risky:** relabelled laws from one target's search become training data for **another**
  unseen target's search. This is transductive learning on the evaluation set, so it must be separated from plain
  lookup (arm P below).

## Data and rights
- **Inputs:**
  - Private dataset `ronarkim/renat-int1`, unchanged: dev_new (105), training pairs, simulator subset and Rust binary.
  - The INT-1 full kernel output: the `lora0` adapter (L0), attached as a kernel-output source.
  - No new upload. No E1-final, strict30, lapx, T3v3 or other locked set ever enters the kernel; INT-1's assertions are
    reused.
- **Model:** official Kaggle `qwen-lm/qwen2.5/transformers/0.5b-instruct/1` (apache-2.0) + RENAT's own L0 LoRA.
- **Generated data:**
  - The only test-time data is laws RENAT samples and executes itself during the run, labelled by the simulator.
  - It stays in `/kaggle/working`; only aggregate JSON is committed.
- **Unchanged rules:** internet off, private kernel, Unsloth from the pinned offline wheels
  (`ronarkim/renat-unsloth-wheels`, as INT-2).
- [FIX] If INT-1 L0's valid rate on dev_new is < 0.30, the round-1 pool is too thin; record that and do not run.

## Protocol (INT-1 protocol, fresh seeds)
- **Targets:** dev_new, 105 unseen combinations × 5 searches × budget 100 executions.
  - Every sample counts, including unparsable ones.
  - A hit means all 6 attributes match.
  - A search stops at its first hit, as in INT-1.
  - The sampler is identical to INT-1: temperature 1.0, top_p 1.0, top_k 20, repetition penalty 1.1, chunks of 25.
- **Search seeds 10–14** (new). Each search seed s defines an independent **world s**: the 105 searches with that seed.
  Information never crosses worlds.
- **Round 1 (shared by all arms):**
  - Every search draws its first 50 samples from L0, with seeds that do not depend on the arm, so round 1 is identical
    in every arm.
  - Round 1 runs once and is reused.
- **Pool of world s:** every valid law executed in round 1 by any of world s's 105 searches, labelled with the
  combination it achieved, deduplicated. Implementation: only labels in dev_new ∪ training combinations are kept (the
  only combinations present in the kernel), so no pool entry can carry a locked-set label; dropped laws are counted.
- **Round 2 (≤ 50 more samples per still-unhit search), arms:**
  - **S (no sharing):** 50 more L0 samples. The INT-1 L0 protocol, split into 2 rounds.
  - **P (pool lookup, no learning):**
    - First, re-execute up to 3 pool laws of world s whose achieved combination equals this search's target.
    - ~~Then use up to 3 pool laws at Hamming distance 1 from the target, ordered by match count.~~ Proposed 0 (see
      Implementation): the simulator is deterministic, so re-executing a law measured at Hamming 1 cannot hit.
    - The rest are L0 samples.
    - Every re-execution costs budget.
    - This is the strong transductive baseline: what sharing gives without any training.
  - **TP (test-time training + the same lookup):**
    - For each world s separately, fine-tune L0 for [FIX: 1] epoch on world s's pool, relabelled in hindsight
      (target = achieved combination). Cap at [FIX: 40] laws per combination.
    - Add an equal-size replay drawn from the INT-1 training pairs.
    - LoRA settings are INT-1's (r32, lr 2e-4, fp16 autocast, LoRA in FP32, seed 3407).
    - Then do P's lookup, and draw the remaining samples from the world-s adapter.
    - 5 short fits, one per world, each starting from L0.
- **References (not tested):**
  - INT-1 L0 (seeds 0–4) and L1.
  - E1 A 0.2286, A0 0.1524 (dev3, same protocol).
  - INT-2 S/SR if available.

## Primary (decided now)
- **TP ≥ P + 3 pp** in per-combination hit fraction.
- Test: one-sided paired sign-flip permutation over the 105 combinations, margin subtracted, 100,000 permutations,
  seed 0. This is `int1_score.py`'s test, p < 0.05.
- Interpretation:
  - Met: learning from one's own test-time experience adds something that lookup does not. This is
    internalisation, not memory.
  - Not met: any TP gain over S is attributed to sharing alone.

## Secondary (reported, no claim without its own threshold)
- P ≥ S + 3 pp (same test): the value of pure sharing.
- TP vs E1 A 0.2286 (reference only; different seeds).
- **Novel expression rules:** hit laws in TP that are present neither in the INT-1 training pairs nor in world s's
  round-1 pool (the TTT model wrote them, it did not copy them).
- Round-2 diagnostics:
  - parse and valid rates;
  - mean matched attributes;
  - copy rate of pool laws;
  - fraction of round-2 hits whose target had a Hamming-1 pool law.
- Per-world TTT data size, training tokens/s, loss, NaN count.
- ENV: used hours, precision, T4 cards visible and used.

## Controls and leak checks
- The kernel asserts that no INT-1 training pair or pool entry carries a label from a locked set.
- The kernel asserts that each world's adapter saw only that world's pool.
- Round 1 is byte-identical across arms (sha256 of the round-1 sample log is logged once).
- The same simulator binary sha256 as INT-1, and the INT-1 parity check (≥ 0.97 on 200 training laws).

## Compute estimate (estimate, not measured)
- **Generation** with the Unsloth path at the INT-2 smoke rate (≈ 30 samples/s on one T4):
  - round 1: 26,250 samples;
  - round 2: ≤ 3 × 26,250 samples;
  - total ≈ 105k samples ≈ 1.0 T4-h.
- **TTT fits:** 5 × (≤ ~5k pool laws + equal replay) × ~130 tokens × 1 epoch ≈ 1.3 M tokens at ~3k tok/s
  ≈ 0.15 T4-h.
- **Execution:** [FIX from INT-1's measured executions/s]. It is CPU-side and overlaps with generation.
- **Total:** ≈ 2–3 T4-h, under 10 % of the ~29 h weekly budget shared with Codex.
  - Single kernel, self-deadline 30 min before 12 h, results written after each arm.
  - A smoke kernel `renat-int3-smoke` (6 combinations, 1 world) must pass first.

## Failure handling
- One retry for an infrastructure or code bug, before any TP number.
- If the primary fails, it is recorded as a failure.
- No change of epochs, caps or lookup rule after seeing any dev_new hit.

## Implementation (12-17, prepared, not pushed; finalise after INT-1)
- Files: `scripts/kaggle/int3_kernel.py`, `scripts/kaggle/build_int3.py`, `scripts/laws/int3_score.py`.
- **L0 adapter source.** The kernel takes whichever is attached and logs the choice and the adapter sha256:
  - a) `kernel_sources: ronarkim/renat-int1-full` (the smoke kernel uses `ronarkim/renat-int1-smoke`). The kernel reads
    `.../int1/lora0/` and INT-1's `int1.json`. This needs a runner change (kernel_sources is rejected today).
  - b) Fallback: private dataset `ronarkim/renat-int1-lora0` holding `renat-int1-lora0.tar.gz` (lora0 + int1.json, our own
    weights). `build_int3.py --adapter dataset --lora0 <dir>` builds it as a .tar.gz, because the runner does not allow .safetensors.
  - The load is strict: r 32 / alpha 32 / INT-1's targets, no missing or unexpected LoRA keys, and the weight sum equals the file's.
  - L0 is kept in memory and restored before every world's fit (checksum asserted).
- **Go/no-go:** in full mode, if INT-1's `L0.valid_rate` < 0.30, the kernel stops before round 1.
- **Engine:** Unsloth offline (27 pinned wheels) as INT-2: parent install, then a fresh child. The sampler is INT-2's:
  - temperature 1.0 and top_p 1.0, passed explicitly;
  - top_k 20 and repetition_penalty 1.1 from `generation_config.json`, logged with its sha256.
  - Generation uses Unsloth's `for_inference` if the batched probe passes. The kernel switches to `for_training` for each
    TTT fit; errors are logged.
- **Seeds.**
  - Round 1 uses L0 keys ("S", target, world, sims) and runs once. Every arm starts from a copy of it.
  - The kernel asserts that each arm's per-search log begins with the identical round-1 log. The sha256 of the round-1 log
    is recorded.
  - S and P draw later L0 samples with the same key family. TP uses ("T", …).
- **Lookup:** LOOKUP_EXACT 3 and **LOOKUP_HAMMING1 0** (draft said 3).
  - [FIX, proposed before any number] The kernel asserts that the simulator is deterministic (200 laws re-executed twice).
    A Hamming-1 law therefore re-measures at Hamming 1 and can never hit.
  - Hamming-1 pool laws still enter TP's fit through relabelling.
  - Set it back to 3 only by a recorded decision.
- **TTT:** 1 epoch, a cap of 40 laws per achieved combination (seeded), an equal replay of INT-1 pairs, and INT-1's LoRA
  hyperparameters. A fresh AdamW and GradScaler are used for each world.
  - The kernel asserts that every TTT law comes from that world's own pool with its measured label.
- **Modes:**
  - smoke: 6 combos, worlds 10–11, chunk 10, round 1 = 20, budget 40. Two worlds, to test the L0 restore and the
    mode switch twice.
  - full: 105 combos, worlds 10–14, chunk 25, round 1 = 50, budget 100.
  - Self-deadline 12 h − 30 min. int3.json is written after round 1, after each arm and after each world. rows.jsonl is
    written after each arm.
- **Logged:** used hours, precision, T4 cards visible/used, install, versions, adapter source/sha256, pool sizes and
  dropped labels, per-world TTT data sha256, tok/s, loss, NaN, peak VRAM, and the round-2 diagnostics of the
  Secondary section.
- **Scoring:** `int3_score.py` imports `int1_score.paired`.
  - Primary: TP vs P, margin 0.03.
  - Secondary: P vs S, margin 0.03; TP vs S, margin 0 (descriptive).
  - It warns if round-1 hits differ across arms.
- **CPU dry run (12-17, tiny random Qwen2, HF path, 1 worker, nice 19):**
  - Kernel-output layout: OK in 108 s. Parity 1.0; simulator deterministic; fake L0 loaded strictly (28 tensors).
    Round 1 shared, pools of 12 per world, TTT fits for 2 worlds with no NaN. Arms S, P and TP ran; round 1 was identical.
  - Dataset-tar layout: OK, source `dataset_tar`, same adapter sha256.
  - Lookup → hit path: unit-tested (the lookup law hit at once, `hit_by=lookup`).
  - Missing-wheels error path: exit 2.
  - Not exercised on CPU: Unsloth itself, and a real L0 (the random model writes no valid law; round-1 samples were
    replaced by training laws, as in INT-2's dry run).
- **Compute (estimate, not measured).** At INT-2's smoke sampling rate (~30 samples/s including execution):
  - ≤ 105k samples ≈ 1.0 T4-h.
  - TTT: 5 × (≤ ~2.6k own + equal replay) × ~130 tokens ≈ 3.4 M tokens at ~2.9k tok/s ≈ 0.3 T4-h.
  - Total ≈ 1.4 T4-h, ≤ 2 T4-h with margin. Smoke ≈ 0.1 T4-h.
