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

## What the latent carries and whether it is used (diagnosis, 12-15 12:50; user directive 11:18)
- **Output dependence between arms:** the R and S models produce identical ops on only **15/180** items (orig) and **9/180** (hold).
  - That is confounded: R and S are separately trained LoRAs, so the difference also includes training noise.
  - The decisive test is **within one model**. Queued: the R adapter evaluated on the holdout with a deranged latent (`6-4812-…-shufflelat-hold`) and with a zero latent (`…-zerolat-hold`), after the prereg arms (N eval, Z).
  - If R-with-shuffled-latent ≈ R → the receiver ignores the content. If it changes outputs but not accuracy → the latent steers the receiver without decodable answer-relevant information.
- **Information content:** the states are the frozen WM-2 GNN per-node states (n_nodes × 96). WM-2's own edit-effect prediction failed (WM-2b/c), so there may be little answer-relevant information to pass on.
  - The next probe is a linear readout of edit effects from these states. If that fails, the bottleneck is the **sender**, not the injection.
- **Decision rule:** if N ≈ Z ≈ R ≈ S, soft-token injection of WM-2 states is closed (no repeats). The alternative is joint training of a sender whose latent is *trained to carry the needed information* (TransNAR-style cross-attention or a JEPA-trained structure–sound space such as SYN-1's), not a frozen failed world model.
