# VIS-INV-8: a third medium licenses operator-level transfer (pre-registered 12-17 02:03 KST)

VIS-INV-7 showed that, with two media, a withheld operator's rule cannot be checked. Hypothesis: if a law-learned
combination rule for (relation R, operator o) also predicts R in a **third, independent medium** (1-D textures,
`scripts/aud/amed.py`, same grammar, built and thresholds fixed at 02:02 before this test), the rule is
medium-general, and transfer of that rule into the visual medium will help.

- **Relations:**
  - REG: law entropy ↔ texture −autocorrelation peak;
  - RATE: law peak frequency ↔ texture spectral centroid.
  - The same law-only experts as VIS-INV-4/6 (seed 0).
- **Third-medium data:** 30,000 random texture compositions (seed 91), measured. **No visual data and no visual test
  are used for the gate.**
- **Per-cell gate:** for each (R, o), law-only expert accuracy on texture rows with operator o, minus the majority
  rate.
- **Target:** VIS-INV-4's measured per-cell transfer (real − vis-only, seed-averaged), already recorded at 00:40:
  - REG ops a..max: +0.344, +0.331, +0.060, +0.153, +0.060, +0.016;
  - RATE: all negative (−0.114 to −0.580).
- **Primary:**
  - (1) the sign rule "gate > 0.05 ⇒ transfer > 0" is right in at least 10 of 12 cells;
  - **and** (2) Spearman ρ(gate, transfer) over the 12 cells > 0.5.
