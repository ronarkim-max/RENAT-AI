# INV-13 results (12-17 04:49 KST): behaviour-space planning. Rejected, and clearly worse on unseen

Prereg: `PREREG-INV13.md` (04:05). Summary: `data/inv13-summary.json`.
- **Combination model:** held-out per-key accuracy 0.81 / 0.69 / 0.73 / 0.61 / 0.63 / 0.70; all six right 0.25.
  Training 22 s per seed.

| set | INV4 | INV8 | INV13 |
|---|---|---|---|
| unseen 8 (120) | 32 | 36 | **13** |
| strict 30 (270) | 122 | 154 | 116 |

- **Unseen:** INV13 loses to INV4 8:27 (p = 0.002) and to INV8 7:30. **Rejected.**
- **Reading:**
  - Abstracting parts to their 6 behaviour categories throws away exactly the within-category detail (descriptor
    magnitudes, the composed law's linearised dynamics) that decides the rarer conjunctions.
  - The plan ranks many abstract plans highly that most concrete groundings do not realise.
  - **The abstraction must be graded, not categorical.** Plan in descriptor space (continuous), not label space.
- **Eight law designs since INV-4 have not moved unseen conjunctions; INV-13 made them worse.** The line stays paused
  as stated in `RESULTS-INV12.md`. This result narrows the next design: continuous behaviour-space planning that keeps
  magnitudes.
