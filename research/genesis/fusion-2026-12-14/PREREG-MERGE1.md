# MERGE-1 prereg: removing the forgetting in the editing adapter (F-035), first step (12-14 18:00, before measurement)

## Absorbed results
- Audit Before You Merge (ICML 2026): naive merging −10.5pp on GSM8K; **Task Arithmetic λ=0.5 stays within one standard error of the baseline**, and TIES d=0.5 also recovers to near baseline.
- MaLoRA, NeuroLoRA: LoRA forgetting tracks the magnitude and direction of the update.
- Hypothesis: the T regression of the WM-3b adapter (−0.062) shrinks sharply with the scale λ, while edit success shrinks more slowly.

## Method (no training, inference only)
- Run the same WM-3b LoRA GGUF in llama-server with `--lora-scaled` at λ ∈ {0.5, 0.75}. λ=1 is the existing 16/180 and T 0.409.
- **λ is chosen only on non-locked indicators:** general_v2 (forgetting proxy) and edit success on the original 180 items. The pick is the largest λ with general_v2 drop ≤ 1 point and the most edit successes.
- **Confirmation (once):** the chosen λ on the new holdout (8000–8029) and on locked V2 T, a single run each. Locked T is never used to choose λ.

## Verdict
- **Forgetting removed:** T drop ≤ 0.05 against Gemma base 0.471 **and** holdout edit success above Gemma base on the holdout (McNemar p < 0.05).
- **Trade-off only:** one of the two.
- **Failure:** neither.
- Next steps (by result): TIES/DARE (merging with other adapters such as T-data LoRAs), O-LoRA/orthogonal-subspace training, and multi-task training mixed with replay data.
