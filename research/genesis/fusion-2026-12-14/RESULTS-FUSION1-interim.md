# FUSION-1 interim (R arm only; S/N/Z training and evaluation queued, 12-15 04:55)
- R (real latent → soft tokens, 318 rows, 40 steps, 4.0 h, VRAM peak 4,627 MiB): original 180 items **13**, holdout 180 items **10**.
- Reference (different trainer, not a direct comparison): WM-3b qlora text LoRA, original 16 and holdout 11.
- No verdict yet: the prereg verdict compares R against S (shuffled), Z (zero) and N (text only) trained with the same code and conditions.
