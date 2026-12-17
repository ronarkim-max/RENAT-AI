# PREREG: ARR-5, scaling ARR-4 on Kaggle T4 (written 12-17 ~18:05 KST, before any ARR-5 number)

First RENAT run on Kaggle free compute (user approval 12-17 17:50; rules HARDWARE.md "Kaggle 무료 컴퓨트").

**Question:** does capacity limit ARR-4? ARR-4 is a 0.48 M-parameter single-layer GRU (E 48, H 192, 6 epochs).

## Change vs ARR-4 (everything else identical: data arr1.npz, split, vocabulary, k-means, ARR-4 objective, no BCE,
validation-fitted τ, sampler, T3 procedure)
- E 96, H 768, 2 GRU layers (dropout 0.1 between layers): about 7.2 M parameters (cap 20 M asserted).
- Up to 30 epochs. The epoch with the lowest **validation** bits is kept (no test or OOD number used).
- Checkpoint every epoch (`resume=1`). The run stops by itself 30 min before the 12 h Kaggle session limit.
- Training seeds 101, 102, 103; test sampling seeds 1001–1005 (as ARR-4R). Float32, TF32 off.
- Compute: Kaggle kernel `ronarkim/renat-arr5`, private, internet off, machine_shape NvidiaTeslaT4. The data is a
  private Kaggle dataset `ronarkim/renat-pdmx-arr1` (arr1.npz only: PDMX CC BY 4.0, license_conflict false rows).
- Code: `scripts/pc/arr_train.py` (unchanged defaults; new options only) + Kaggle main from `scripts/kaggle/build_arr5.py`.

## Checks before the real run
1. PC regression: default `variant=4` reproduces ARR-4 (test bits 3.087 ± 0.005) after the code change.
2. Local smoke on the PC (48 songs, 2 epochs, ARR-5 architecture) finishes and writes arr5.json.
3. Kaggle smoke kernel `ronarkim/renat-arr5-smoke` (same tiny config on T4) finishes.

## Primary (vs ARR-4R reference; mean over the 3 training seeds, AND at least 2 of 3 seeds individually)
1. Test bits ≤ **3.025** (≥ 2% below ARR-4's 3.087) AND OOD bits ≤ **2.604** (≥ 2% below 2.657).
2. ARR-4's T3 criteria still hold: |sampled − real selfsim| ≤ 0.0417 at lag 4 and ≤ 0.0229 at lag 8
   (mean over the 5 sampling seeds); verbatim 8-bar train-copy rate ≤ 5%.

Failure of (1) = capacity is not the bottleneck at this data size (8,138 songs); recorded as a failure.
Also reported: validation curve, selected epoch, chosen τ, wall-clock on T4, parameter count, environment.
