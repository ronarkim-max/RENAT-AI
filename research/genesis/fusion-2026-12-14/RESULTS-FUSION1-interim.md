# FUSION-1 interim (R arm only; S/N/Z training and evaluation queued, 12-15 04:55)
- R (real latent → soft tokens, 318 rows, 40 steps, 4.0 h, VRAM peak 4,627 MiB): original 180 items **13**, holdout 180 items **10**.
- Reference (different trainer, not a direct comparison): WM-3b qlora text LoRA, original 16 and holdout 11.
- No verdict yet: the prereg verdict compares R against S (shuffled), Z (zero) and N (text only) trained with the same code and conditions.

## S arm (shuffled latent) scored, 12-15 11:30
| Arm | original 180 | holdout 180 |
|---|---|---|
| R (real latent) | 13 (rescored: identical) | 10 |
| S (latent from another work) | **16** | 8 |
- R is not ahead of S: original R < S by 3, holdout R > S by 2. Not significant in either direction.
  - So far there is **no evidence that the latent content (which work it came from) helps**.
  - If N (text only) and Z (zero latent) also land near 10–16, the soft-token gain is 0, and what remains is the LoRA text-learning effect.
- Still no verdict. N training is at step ~10/40 (PC); then N eval → Z training and eval. Item files are in `data/fus1-*-items.*.json`.
