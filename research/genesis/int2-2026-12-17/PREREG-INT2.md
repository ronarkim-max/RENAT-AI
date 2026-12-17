# PREREG INT-2: SOAR's refinement operator for laws, Kaggle T4

**FINAL 12-17 23:59 KST** (finalised after INT-1 NOT MET, F-055; before any INT-2 full number; only infrastructure smoke numbers seen). Drafted 12-17 ~21:10 KST while INT-1 (`ronarkim/renat-int1-full`) was running, before any INT-1 or INT-2
number. Finalise after INT-1's result and before running; items marked [FIX] must be decided then. No tuning on dev_new.

## Why, and what is absorbed
- INT-1 uses only SOAR's *sampling* operator (target -> whole law).
- SOAR (Pourcel, Colas, Oudeyer, ICML 2025, arXiv 2507.14172, github.com/flowersteam/SOAR) also learns a *refinement*
  operator:
  - The prompt holds the previous program and its execution feedback (which examples it got right or wrong).
  - Search is Sample&Refine. Half the budget samples, half refines. Parents are picked by REX: Thompson sampling on the
    parent's accuracy, C=20.
  - Refinement training keeps (incorrect parent -> correct child) pairs, capped per task and balanced over parent-accuracy bins.
- **Our adaptation.** SOAR leaves hindsight relabelling for refinement as future work. We use it, and it is exact here:
  for any two related executed laws A (achieved a) and B (achieved b, b != a), "target=b, previous=A(a) -> B" is an
  incorrect-parent -> correct-child pair.
  - The feedback is per-attribute: each of the 6 attributes is marked ok or x, plus the match count.

## Data (own, existing executed laws only; `scripts/laws/int2_data.py`; no new simulation)
- **Related pairs:**
  - (traj) Consecutive steps of one E1 trajectory (`var/e1/data.jsonl`, read-only). There are 24,339 such pairs with a != b.
  - (edit) Two E1 laws that differ in exactly one of scale/f0/f1/out. 68,297 such pairs, at most 6 per shared key.
- Both directions are used.
- Per target: at most 160 pairs, round-robin over parent-match bins 0-2/3/4/5.
- Result: **16,751 refinement pairs on 133 training targets**.
  - By source: traj 4,420, edit 12,331.
  - By bin: 0-2: 4,727; 3: 4,291; 4: 4,086; 5: 3,647.
- Length: prompt+law ≈ 562 chars. Tokens (estimate, with a local Qwen3.5 tokenizer, not Qwen2.5): prompt 165, law 96,
  total 261 (p95 310, max 351).
- Only the 134 INT-1 training combinations appear, as targets or as measured labels. dev_new, E1 sets and exclusions are
  asserted absent.
- Dataset `ronarkim/renat-int2` (private): the INT-1 contents plus `refine_pairs.jsonl` and `int2_data.py`. Built by
  `scripts/kaggle/build_int2.py`. Upload only with approval.

## Model and training
- Model and LoRA settings are as in INT-1: Qwen2.5-0.5B-Instruct (official Kaggle model), LoRA r32 on all linear
  layers, fp16 autocast with LoRA in FP32, lr 2e-4, batch 16, 2 epochs, seed 3407, loss on law tokens only.
- **One LoRA on both tasks:** the 25,186 INT-1 sampling pairs plus the 16,751 refinement pairs, shuffled together.
- **Training uses Unsloth (decided 12-17 ~21:30, before any INT-2 number).** This is an engineering speed change only.
  Loss, data, LoRA settings (r32, alpha 32, all linear layers, seed 3407), the manual FP16-autocast + GradScaler loop with
  LoRA in FP32, and the whole search protocol are unchanged. `USE_UNSLOTH=True` in `int2_kernel.py`: offline install of the
  27 pinned wheels from private dataset `ronarkim/renat-unsloth-wheels` (`--no-index --no-deps --require-hashes`, as the
  proven `unsloth_offline_smoke.py`; a failed install stops the run before training), then a fresh child process,
  `FastLanguageModel` (fp16, no 4-bit, local files only), Unsloth gradient checkpointing. Expected ≈3× INT-1's 2,450 tok/s
  (ACCEL-1 measured 2.93×; estimate for this data). The installed transformers is 5.18.0; the image version is logged
  next to it. Generation uses `FastLanguageModel.for_inference` only if a batched-sampling probe passes; the path is logged.
  `INT2_UNSLOTH=0` keeps the plain HF + PEFT path (used by the CPU dry run).
- **Sampler parity with INT-1.** INT-1 passed only temperature=1.0, top_p=1.0; top_k, repetition_penalty and eos came
  from the model's `generation_config.json`. INT-2 reads that file, logs it with its sha256, the loaded
  `model.generation_config` and the match, and passes the file's top_k / repetition_penalty / eos explicitly, so INT-1 L0
  stays a valid reference on either path.
- **The first INT-2 Kaggle run must be the smoke kernel `renat-int2-smoke`** (checks the offline install, Unsloth training
  on padded batches, the generation path and the sampler log). The full run starts only after the smoke passes.
- DECIDED: epochs 2, all 16,751 refinement pairs and all 25,186 sampling pairs. About 7.1 M tokens per epoch at the smoke-measured 2,957 tok/s gives about 80 min of training. The whole run, with Unsloth generation about 5x faster than INT-1, is estimated at 2.5-3 T4-h, under the 11.5 h self-deadline.
- dev_new: 105 combinations x 5 searches (seeds 0–4) x 100 executions. Every sample counts. A hit means all 6 attributes match.
- **S**: sampling only, chunks of 25. This is INT-1's L0 protocol, run with the joint LoRA.
- **SR**: the first chunk is sampled. Its sampling seed does not depend on the arm, so it is identical to S's first chunk.
  - Every later chunk refines. Each sample picks a parent among this search's executed valid laws by REX
    (C=20, h = matches/6).
  - If there is no valid parent, that chunk is sampled.
  - DECIDED 12-17 21:15 (before any INT-2 number): SAMPLE_CHUNKS = 2, i.e. SOAR's 50/50 sample/refine split (50 sampled, then 50 refined).
- References (not tested):
  - INT-1 L0 and L1.
  - E1 A 0.2286, A0 0.1524 on the same protocol.

## Primary (to be fixed before running)
- **SR ≥ S + 5 pp** in hit rate. The test is a one-sided paired sign-flip permutation over the 105 combinations
  (per-combination hit fraction), p < 0.05 (`paired_test`, 20,000 permutations).

## Also reported
- Parse and valid rates.
- Combinations ever hit.
- Hit laws not in any training law (novel).
- Refinement diagnostics: parent copy rate, child valid rate, and the rate at which the child matches more attributes than its parent.
- Training tokens/s, loss, NaN steps.
- ENV log: used hours, precision, T4 cards visible/used.
- Self-deadline 30 min before 12 h. Results are written after each arm.

## Failure handling
- One retry is allowed for an infrastructure or code bug only, before any S/SR number.
- A failed primary is recorded as a failure.
- The smoke kernel `renat-int2-smoke` must finish before the full run.

## Dry run (local CPU, 12-17)
- `INT2_MODE=dry INT2_LOCAL=1`: tiny random Qwen2, local genesis + Rust simulator, 1 worker. Finished in 45 s.
- Parity 1.0. Two training steps, with no NaN.
- S and SR both ran. SR made 16 refine samples, which exercises the REX parent pick, the refine prompt, generate and execution.
  - In the dry run only, the sampled chunks were replaced by training laws so that valid parents exist.
- Rerun after the Unsloth change (12-17 ~21:35, HF path, run as `child`): OK in 29 s, parity 1.0, 2 steps no NaN, S and SR
  ran (8 refine samples), sampler log written. The Unsloth path itself cannot run on CPU. It was checked statically against
  `unsloth_offline_smoke.py`. The parent's missing-wheels error path was tested (exit 2, error in int2.json).

## Smoke result (12-17 21:43 KST, kernel ronarkim/renat-int2-smoke v1; infrastructure only, no criterion uses it)
- Offline Unsloth install: rc 0 in 53 s (27 wheels). Parity 1.0. Run total 0.076 T4-h on 1 of 2 visible T4s, FP16 autocast with LoRA in FP32.
- Training, 1,200 mixed examples: **2,957 tok/s** (INT-1 HF path 2,477). Unsloth gains only about 1.2× here because the batches are short and padded; ACCEL-1's 2.9× was on fixed 512-token rows. Peak VRAM 5,684 MiB, no NaN, grad scale 65,536.
- Generation through `unsloth_for_inference` worked (batched probe passed). Arm S did 12 searches × 30 samples in 12 s. INT-1's HF smoke did 12 × 20 in 46 s, so sampling is about 5× faster (estimate from two smokes).
- **Effective sampler confirmed** from the model's generation_config.json (sha256 e558847a…, the same file INT-1 loaded):
  - top_k 20, repetition_penalty 1.1, eos [151645, 151643]
  - temperature 1.0 and top_p 1.0 passed explicitly
  - INT-1 therefore sampled with top_k 20 and repetition penalty 1.1, not with plain temperature 1.0.
- The SR refine path ran: 120 refine samples, 0% parent copies, 29% valid, 5% better than parent. Hit rates are not meaningful on 6 smoke combinations.
