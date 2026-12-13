# Quantization Pareto results (preliminary, 12-12 18:20)

Measured on GTX 1660S 6 GB with llama.cpp b12977, greedy, one run per condition. Full log: `results/39419-41xx-*`.

| Format | Size (GB) | pp512 tok/s | tg128 tok/s | ppl-dev | Locked V2 D score | D valid rate | probe v1 | probe v2 |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 4.61 | 261 | 48.7 | 1.994 ± .026 | 0.073 | 0.167 | 0.925 | 0.942 |
| Q6_K | 3.56 | 277 | 57.9 | 1.980 ± .025 | 0.158 | 0.250 | 0.975 | 0.958 |
| Q5_K_M | 3.18 | 272 | 66.2 | 1.952 ± .024 | 0.164 | 0.278 | 0.925 | 0.942 |
| Q4_K_M (ours, imatrix) | 2.82 | 274 | 71.3 | 1.961 ± .025 | 0.154 | 0.278 | 0.900 | 0.917 |
| IQ4_XS | 2.62 | 272 | 74.2 | 2.025 ± .027 | 0.091 | 0.194 | 1.000 | 0.942 |
| Q3_K_M | 2.35 | 272 | 64.2 | 1.932 ± .023 | 0.158 | 0.278 | 1.000 | 0.958 |
| IQ3_XXS | 1.95 | — | — | — | — | — | — | — |
| Q2_K | 2.02 | 251 | 68.1 | 1.901 ± .022 | **0.008** | 0.028 | 0.775 | 0.858 |
| Official Q4_K_M (OFF, in production) | 3.03 | 272 | 69.1 | 2.036 ± .027 | same-day 5031 pending | | | |

## Interpretation (preliminary)
- **ppl-dev cannot tell the formats apart.**
  - Every format sits around 1.90–2.04, and Q2_K comes out lowest.
  - The dev text (curriculum and law-task style) is so formulaic that perplexity is a poor quality proxy here.
  - Do not use ppl to judge.
- **Locked V2 D varies widely from run to run.**
  - Q8_0 (closest to F16) scored lowest among the usable formats at 0.073, while Q3_K_M scored 0.158.
  - A single greedy run on 36 cases cannot resolve differences of about 0.08.
  - Only Q2_K is a clear collapse: 0.008, valid 1/36, probe v1 −0.15.
- **Speed:** generation is fastest at Q4_K_M/IQ4_XS (71–74 tok/s). Q8_0 is slow (48.7) because of memory bandwidth.
- **IQ3_XXS:** the quantize output file has an invalid header (`invalid magic`), so it was not measured. Needs a re-quantize.
- **T3v3 adapter survival:** cannot be measured. The adapter has tensor-name compatibility issues with our conversion (F-028).

## Verdict (per the pre-registration; final after the same-day OFF D comparison)
- **Candidate:** Q3_K_M (2.35 GB). It is 22% smaller than OFF, with probe v1/v2 drops ≤ 0 and D not lower (0.158 vs Q4 runs 0.15).
  - The paired comparison against same-day OFF D (5031) and the T3v3 condition are still missing, so it is not adopted yet.
- **Rejected:** Q2_K (collapse).
- **Lessons and next steps:**
  - Measure the quality of a low-bit format with repeats (seeds or temperature) or paired comparisons, not a single greedy run.
  - These results carry straight over to choosing the 9B quantization. Starting with 9B at Q4_K_M; if needed, measure Q3_K_M (estimated 4.5 GB for 9B) for full GPU offload.

## Paired comparison against same-day OFF (12-12 20:27, 5031: OFF D 0.087, valid 5/36), locked V2 D, bootstrap 10k

| Format | Difference vs OFF | 95% CI |
|---|---|---|

## Paired comparison against same-day OFF (12-12 20:27, 5031: OFF D 0.087, valid 5/36), locked V2 D, bootstrap 10k

| Format | Difference vs OFF | 95% CI |
|---|---|---|
| Q8_0 | -0.014 | [-0.091, +0.056] |
| Q6_K | +0.072 | [-0.008, +0.171] |
| Q5_K_M | +0.077 | [-0.031, +0.191] |
| Q4_K_M | +0.067 | [+0.004, +0.140] |
| IQ4_XS | +0.004 | [-0.063, +0.072] |
| Q3_K_M | +0.071 | [+0.018, +0.138] |
| Q2_K | -0.078 | [-0.165, -0.009] |
**Final verdict (pre-registered rules):**
- **Q3_K_M (2.35 GB) is adopted as the low-resource default candidate.**
  - It is not lower than OFF; it is actually +0.071 [+0.018, +0.138].
  - Probe v1/v2: 1.00/0.958 vs OFF 4B Q4 0.90/0.92, so no drop.
  - The T3v3 condition cannot be measured because of F-028. Before using it as an adapter base, regenerate the LoRA (or fix the name mapping).
- **Q2_K is rejected:** −0.078 [−0.165, −0.009].
- **Note:** our Q4_K_M (with imatrix) and Q3_K_M were both significantly higher than OFF, the official build that has been in use.
  - The calibration text matches the task form (curriculum and law tasks), so task-specific imatrix is one candidate explanation.
  - Another is a difference in the conversion build. Not separated yet; it needs repeats.
- The operating server is not switched automatically. Q3_K_M is recorded as the default candidate; a switch needs a separate decision, after checking adapter compatibility.

## Correction: adapter survival (12-13 06:35) — "Q3_K_M as default candidate" is withdrawn
| Base | Adapter | law-eval v3 pass / distinct passing |
|---|---|---|
| Official Q4_K_M (OFF) | t3v3 (original) | 0.60 / 11 |
| **Ours Q8_0 (fused)** | **t3v3-fused** | **0.867 / 15** |
| Ours Q4_K_M (imatrix, fused) | t3v3-fused | 0.00 / 0 |
| Ours Q3_K_M (imatrix, fused) | t3v3-fused | 0.00 / 0 |
| Ours Q3_K_M (imatrix, **unfused**, no-shared-merge) | t3v3 (original) | 0.00 / 0 |

- **The F-028 fix is verified:** the fused adapter works on Q8_0, actually above OFF at 0.867 / 15 distinct.
- **The cause of the 0 is low-bit quantization of the attention/linear-attention projections, not fusion.** The unfused Q3 also gives 0.
- **Comparing tensor types:**
  - OFF keeps all attention and linear-attention projections in **Q8_0** (attn_q/k/v/output, attn_qkv/gate, ssm_alpha/beta, ssm_out) and lowers only the FFN to Q4_K. That is the dynamic mixed-precision recipe from outside.
  - Ours brought those projections down to Q3_K/Q4_K too. The base model's D actually rose, but the adapter effect (the trained gating) disappeared.
- **Conclusion:**
  - An imatrix whose calibration is close to the task form can raise the base model's score while breaking compatibility with adapters.
  - The quantization verdict must include **adapter survival** as a condition.
  - Q3_K_M (uniform) is withdrawn as an operating candidate.
- **Next (in progress, 4021a–c):**
  - The "MIX8" recipe: attention and linear-attention projections in Q8_0, FFN in Q3_K/Q4_K (absorbing the OFF recipe).
  - Measure its size, adapter survival, base D and speed.

## MIX8 result (12-13 07:41–08:01): attention precision alone does not explain it
| Base | Size | law (t3v3-fused) pass / distinct | base D (valid) | 
|---|---|---|---|
| MIX8-Q3_K_M (attention/linear-attention Q8_0, FFN Q3_K, our imatrix) | 3.08 GB | 0.117 / 3 | 0.135 (9/36) |
| MIX8-Q4_K_M (same, FFN Q4_K) | 3.39 GB | 0.00 / 0 | 0.090 (6/36) |

- Raising the attention precision to Q8_0 like OFF did not bring the adapter effect back. MIX8 is also no smaller than OFF, so it is rejected.
- The main remaining difference is **our imatrix (task-like calibration text)**. Q8_0 hardly uses an imatrix, and it works.
- Next (4024a–d): uniform Q4_K_M/Q3_K_M **without an imatrix**; law (adapter) + base D.

## No-imatrix result (12-13 10:03–10:19): the imatrix alone does not explain it either
| Base (fused conversion, no imatrix) | law (t3v3-fused) | base D (valid) |
|---|---|---|
| Uniform Q4_K_M | 0.033 / 1 | 0.143 (8/36) |
| Uniform Q3_K_M | 0.00 / 0 | **0.000 (0/36)**: the base itself collapses |

- Neither dropping the imatrix nor raising attention precision (MIX8) restores the adapter effect. Only Q8_0 works (0.867).
- Ruled out: the tensor-name mapping (Q8 works), attention precision alone (MIX8), and the imatrix alone (noimx).
- Untested: the combination of MIX8 + no imatrix, which is closest to the OFF recipe (4030–4032).
  - If that also gives 0, the cause narrows to the fused conversion + low-bit FFN interaction, or a conversion difference from OFF.
  - Operating rule until then: **adapter bases are OFF (unfused, original adapters) or our Q8_0 (fused adapters)**.
- The imatrix rescued the base itself at low bits: with an imatrix, Q3 base D is 0.158; without one it is 0.

## OFF-equivalent recipe (12-13 11:12): unfused + attention/linear-attention Q8_0 + FFN Q4_K + no imatrix
- t3v3 (original adapter) law: **0.183 / 5 distinct.**
  - Better than the fused MIX8-noimx (0.067), but well short of OFF's 0.60 / 11.
- Interpretation: the adapter effect fades sharply at low bits in our conversion line. Fusion makes it worse, but even after removing fusion, imatrix and attention precision as causes, it still falls short of OFF.
  - The remaining difference is OFF's own production pipeline (calibration, conversion version). Not reproduced.
- **Conclusion and operating rule:** low-bit quantization while keeping a 16-bit adapter applied at run time is fragile.
  - **Adapter use is limited to Q8_0 (fused adapter, 0.867 / 15) or OFF + original adapter.**
  - The low-bit path switches to the standard **merge → quantize** practice: fold the adapter into the f16 base, then quantize with imatrix. That needs the `adapter_tools.py` approval.
  - Next candidate: quantization-aware adapters (QA-LoRA/LoftQ family).
