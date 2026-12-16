# VIS-INV-5 results (12-17 01:01 KST): the seen-operator validation gate fails

Prereg: `PREREG-VINV5.md` (00:40). Script: `scripts/vis/vinv5.py`.
- **Logging bug:** run 1 crashed while *saving* (numpy int64 in JSON) after all 12 conditions had printed. Its log is
  kept (`vinv5-run1.log`); the seed-averaged numbers below are from it. A rerun with the same seeds is producing the
  per-composition data for criteria 2/3.

| condition | gated (chosen w per seed) | vis-only | real (w = 1) |
|---|---|---|---|
| REG op a | 0.665 (0.1, 0, 0.3) | 0.449 | 0.777 |
| REG op b | 0.457 (0, 0, 0) | 0.457 | 0.794 |
| REG add / sub / mul / max | 0.644 / 0.561 / 0.582 / 0.633 | 0.629 / 0.545 / 0.582 / 0.636 | 0.665 / 0.699 / 0.642 / 0.643 |
| RATE op a / b | 0.511 / 0.444 | 0.565 / 0.536 | 0.447 / 0.405 |
| RATE add / sub / mul / max | 0.498 / 0.545 / 0.816 / 0.250 | 0.802 / 0.722 / 0.816 / 0.795 | 0.293 / 0.280 / 0.266 / 0.247 |

- **Criterion 1** (gated ≥ vis-only − 0.01 in at least 10 of 12): **7 of 12. Not met.**
- **What failed:**
  - On seen operators the validation accuracy barely separates the weights, so the gate mostly picks w = 0 or 0.1.
  - For REG this throws away most of the transfer: op b falls to 0.457, where real gives 0.794.
  - For RATE even w = 0.1 does serious harm on the withheld operator (op max: 0.250 vs 0.795), which seen-operator
    validation cannot see.
- **Lesson:** whether another medium's relation can be trusted *for an operator this medium has never seen* cannot be
  read from operators it has seen. Seen operators are where the visual data already decides; the law data's
  influence shows only on the unseen one.
  - A workable gate needs a signal about the *mapping itself*: for example, agreement between the two media's
    rank → level functions on the shared operators measured *without* visual training (law-only expert applied to
    visual seen-operator rows), or LABC-style contrast.
  - It is the next design; it is not run blind.

## Rerun complete (01:23): per-composition statistics
- The rerun with the same seeds reproduced the run-1 numbers.
- **Criterion 1:** 7 of 12. Not met.
- **Criterion 2 (REG gated > vis-only):** 8,307:4,697, p ≈ 1e-222. Met. Most of the gain comes from op a, where the
  gate kept some law weight.
- **Criterion 3 (RATE not worse):** gated is worse than vis-only, 4,512:21,691. **Failed badly.**
- **Overall: rejected**, as stated above.
