# VIS-INV-9: a prospective test of the edge gate on a new edge (law → 1-D textures) (pre-registered 12-17 02:05 KST)

VIS-INV-8 measured per-cell gates on the law ↔ texture edge (see `vinv8.json`). Predictions are fixed now, from those
gates alone (sign rule: gate > 0.05 ⇒ transfer > 0; otherwise ≤ 0):
- **RATE:** op a and op b positive; add, sub, mul and max not positive.
- **REG:** all six ops not positive.

## Transfer measurement (VIS-INV-4 protocol in the texture medium)
- **Texture data:** 100,000 random compositions (seed 92) → measured rows.
- **Per (relation, withheld op):** experts real (textures minus that op, plus law) vs texture-only, seeds 0/1, 4,000
  steps. Accuracy on 3,000 held-out texture compositions with that op (seed 93).
- **Primary:** the pre-registered sign predictions are right in at least 10 of 12 cells.
