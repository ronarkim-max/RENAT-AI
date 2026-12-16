# INV-6R: recheck with seed ensembles (12-16 21:52 KST). PASS on the strict 30; no effect on unseen combinations

Prereg: `PREREG-INV6R.md` (20:00). Script: `scripts/laws/inv6r.py`. Summary: `data/inv6r-summary.json`.

## Strict 30 (3 training seeds × 30 wishes × 3 search seeds = 270 pairs)
| model | INV4 exact | INV6 exact |
|---|---|---|
| seed 0 | 40 | 58 |
| seed 1 | 43 | 53 |
| seed 2 | 39 | 61 |

- Pairs where the arms differ: INV6 59 vs INV4 9, **p = 3.9e-10**. INV6 is ahead in every model seed.
- **PASS.** The INV-6 gain on the strict benchmark survives the seed variance found in F-044.
- Per try, exact success goes from about 0.45 to 0.65. The single-run figures (14 → 22 of 30) were a favourable draw
  but in the right direction.

## Unseen 8 (INV-7 test combinations; secondary, 120 pairs)
- INV6 14 vs INV4 18, p = 0.60. Per model: 17/11, 5/8, 10/9.
- **No effect.** On combinations further from the training distribution, the forward verifier (Table's
  linearisation model) does not help, and with model seed 0 it may hurt.
- This qualifies the INV-6 claim: the verifier helps where its predictions are calibrated, which is near the training
  distribution.

## Consequence
- The next law step is not distilling the current verifier as it is.
- The verifier first has to be shown to generalise to unseen combinations, or be trained on RENAT's own experience
  (hindsight rows) rather than warm-up random rows.
- Also record: across training seeds, INV-4 alone varies by about 10% (39–43 of 90 tries).
