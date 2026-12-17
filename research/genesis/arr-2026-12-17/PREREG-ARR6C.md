# PREREG ARR-6C: data-effect control for ARR-6S (written 12-18 08:40 KST, before any ARR-6C number)

Approved by the user's strategy-D directive (12-18 08:24): a local control to separate the data effect.

**Why:** ARR-6S (MET, −7.3% / −8.0% vs ARR-4) changed three things together:
- the data (3.9×);
- the epoch cap (6 → 30);
- the epoch choice (last epoch → validation-selected).

**ARR-6C:** the ARR-6S recipe on ARR-1's data. Everything else is identical to ARR-6S job 9-4002:
- ARR-4 size (E 48, H 192, 1 layer);
- variant 4, up to 30 epochs, validation-selected epoch;
- ARR-4's rhythm centres; the same eval songs (ARR-1 val/test/OOD 405/359/286);
- training seeds 101–103, sampling seeds 1001–1005;
- FP32 on the PC GTX 1660 (local, one job).
- Data: arr1.npz (7,088 training songs).

**Decomposition (descriptive, decided now):**
- Recipe effect = ARR-6C − ARR-4 (3.087 / 2.657).
- Data effect = ARR-6S − ARR-6C (2.862 / 2.444).
- Report both on test and OOD, as means over 3 seeds with the per-seed range.
- Rule: the data effect is called "real" if ARR-6S beats ARR-6C on test and OOD in all 3 seeds and the mean gap is ≥ 1%.
- Otherwise the ARR-6S gain is attributed mainly to the recipe, and RESULTS-ARR6S gets an explicit correction.

**Also reported:** the validation curve, the selected epoch, and the T3 gaps and copy rate (same criteria as ARR-5/6).
This is a control, not a promotion test. No locked evaluation is involved.
