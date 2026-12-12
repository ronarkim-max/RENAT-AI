# Qwen3.5-9B base vs 4B results (12-12 21:00, verdict per PREREG-9B)

All measurements were local (GTX 1660S 6 GB). The locked V2 grader is 8030a273, unchanged, and nothing was sent outside. The 4B numbers were re-measured the same day (5030–5043).

| Metric | 4B base (official Q4) | 4B best | **9B base (Q4_K_M, our imatrix)** |
|---|---|---|---|
| Locked V2 D | 0.087 (valid 5/36) | — | 0.115 (7/36) |
| Locked V2 **T** (adopted harness) | 0.184 (13/36) | T1c+T **0.271** (14/36) | **0.283 (18/36)** |
| law-eval v3 (n=60) pass / distinct passes | 0 / 0 (grammar on or off) | T3v3 **0.60 / 11** | 0 / 0 (grammar on or off; 26 distinct answers) |
| obs edit G2 / F3 / G3 / F4 / G4 | 16/16 · 6 · 2 · 2 · 3 | — | 16/16 · 7 · 3 · 2 · 2 |
| forgetting probe v1 / v2 | 0.90 / 0.92 (our Q4) | — | 1.00 / 0.975 |
| generation speed | ~70 tok/s | same | 37 tok/s (full GPU offload, llama-bench); **14.6 tok/s** on server ctx 16k (auto fit, 4.5 GB VRAM) |
| T wall time (36 cases) | 456 s | 194 s | 1743 s |

Paired bootstrap on T (10k resamples, per-case difference):
- 9B − 4B-best(T1c): **+0.013 [−0.142, +0.158]**
- 9B − 4B base: **+0.099 [+0.032, +0.168]**

## Verdict (rules fixed in advance)
- **Default base adoption: no.** On T, 9B does not exceed 4B-best by +0.05 with a CI that excludes 0.
  - Per the rule, **T3v3b runs as planned**: moved back from jobs-held into jobs.
- **Facts recorded:**
  1. The untrained 9B **reaches the same level as the task-trained 4B (T1c)** on T and beats 4B base significantly (+0.10).
     - The size jump buys about as much as the T1c training did.
  2. Law invention is **0 for both base models**. Only the task-trained T3v3 adapter passes (0.60).
     - The bottleneck on this task is not model size but learning the task's form and search space.
  3. Critic: the 4B proposed the same edit four times. The 9B changed the three laws' slew times (As/Bs/Cs) and the bell decay, which is the intent ("slowly moving cascade").
     - That edit links cause to intent, but it is one sample, and all its judgements were "intended".
  4. Cost: in server mode 9B is 3.8× slower than 4B (layer split in 6 GB).
- **Next decision (based on the facts above, not on adoption):**
  - The 9B gain and the training gain are of similar size. If they add up, **a 9B task adapter** is the most promising next step.
    - Whether a 9B QLoRA fits in 6 GB (about 5 GB of NF4 weights) is the first thing to check.
    - If it doesn't fit, distill 9B outputs, filtered by an oracle with a diversity condition, into 4B.
  - Choose after the T3v3b result; avoid repeat training.
  - In parallel, S-PERCEPT (approval pending) measures how much the 9B vision path helps sensory understanding.

## Speed comparison conditions (added 12-13 00:15, to keep different aggregations from being mixed)
- **llama-bench tg128 (same tool, full GPU offload):** 4B Q4_K_M (ours) 71.3 tok/s, 9B Q4_K_M 37.4 tok/s → **1.9×**.
- **Server run (ctx 16k):** the 9B didn't fit entirely in 6 GB and the server's auto-fit offloaded only some layers. In this state the 9B is 14.6 tok/s (server log). The 4B server tok/s was not measured under the same conditions.
- **Whole-task wall time (locked V2 T, 36 cases, same harness):** 4B base 456 s vs 9B 1743 s → **3.8×**. This includes the generation-length difference: the 9B produces more valid plans and more output.
- Choosing ctx or KV quantization so that the 9B fits entirely is still to be done (likely ctx 8k or KV q8).

## 9B QLoRA feasibility smoke test (3977, 12-13 02:44–03:07)
- Setup: 16 sequences, seq 1024, rank 8, NF4, fp16 compute, torch reference linear-attention kernel (fla not supported).
- **VRAM peak 8,046 MiB on a 6,144 MiB GPU.** The overflow spills into Windows shared memory (system RAM). After load it already uses 7,602 MiB.
- **Speed:** 350–380 s per optimizer step (4 sequences), about 90 s per sequence. Loss 1.02 → 0.96 (4 steps), so it does learn.
- Extrapolated: 800 rows × 1 epoch ≈ **20 hours**, vs about 5.5 h for the 4B. Shared-memory thrashing also slows other work on the PC.
- **Verdict: 9B task adapters on this GPU are rejected as impractical** (it works, but the cost isn't worth it).
  - 9B on this PC is used as a **teacher and offline generator**: inference only, then distilled into 4B after oracle filtering.
  - Direct 9B adaptation is postponed until a 24 GB-class GPU is available (no purchase approval requested).
