# INV-11: library learning with the sleep phase (the proposer is retrained on the grown library) (pre-registered 12-17 00:14 KST)

INV-10 grew the library without retraining, and it hurt. DreamCoder's recognition model is retrained after each
library update. INV-11 does exactly that, with the INV-4 recipe unchanged.

- **Library:** the same 899 curated compositions as INV-10, so library parts are themselves two-level compositions.
  Parts: 1,960.
- **Sleep data:**
  - the Table handoff rows (base indices are unchanged) plus 300,000 random compositions over the grown library
    (seed 1101);
  - hindsight labels, with the same exclusions as INV-4 (strict, locked and eval combinations, so also the unseen-8
    set);
  - replay audit on 1,000 rows, 0 mismatches required.
- **Training:** the INV-4 recipe (8 epochs) at training seeds 0/1/2 → `var/inv4/lib-g{0,1,2}`.
- **Test** (the same protocol as INV-8/9/10):
  - **INV4-lib** (retrained, grown library) vs **INV4-base** (original networks and library);
  - unseen 8 × 5 search seeds × 3 models, and strict 30 × 3 × 3; budget 100.
- **Primary:** INV4-lib > INV4-base on unseen 8, pooled sign test p < 0.05.
- **Secondary:** the strict set, and seconds per wish.
