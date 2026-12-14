# FUSION-1 prereg: does a world-model latent carry real intelligence? (12-14 17:50 KST, before training)

## Question
When the frozen GNN world model's per-node latent states enter Gemma-4-E4B as soft tokens through a projector, does edit success rise? If it does, is the cause the **information in the latent**, or simply more parameters or more training?

## Arms (identical: rows, order, steps, LoRA r8, projector, lr 1e-4, accum 8, seq 1536, seed 0, 320 rows)
- **R real:** this work's latents.
- **S shuffle:** another work's latents (fixed derangement). Same distribution, same parameters, same compute; only the information is wrong.
- **Z zero:** zero vectors through the same projector. Same parameters and compute, no information.
- **N none:** no latent tokens (text only; same script, LoRA and steps). The projector is unused.
- Reference: WM-3b (qlora_train, the same 320 rows) 16/180. Training code differs, so it is reference only.
- Row identity: the train log records `row_ids_sha`, which must match across all arms (otherwise the run is invalid).

## Test sets
1. **The original 180 items** (works 6000–6029). Indirect overfitting is possible because these have been seen repeatedly, so they are secondary.
2. **New independent holdout: works 8000–8029, 180 items** (`var/wm3-hold-act`). Generated 12-14 17:40 and used by no model, no frontier, and no tuning before this. **The primary verdict uses this set.**

## Verdict (primary = holdout)
- **Latent information transfer confirmed:** R > S **and** R > Z, each by McNemar p < 0.05, **and** R ≥ N.
- **Benefit without information transfer:** R > N but no difference from S/Z. That would be a parameter or regularization effect, not intelligence transfer.
- **Rejected:** R ≤ N, or no difference from S.
- Regression: locked V2 T must not drop more than 0.05 from Gemma base 0.471, and general_v2 must not drop more than 5 points (measured on R only).
- Cost: report peak VRAM, seconds, tokens and trainable parameters for each arm.

## Run order (PC runner queue)
R → S → N → Z (each about 4 hours). Evaluation runs right after each arm, on both test sets.
