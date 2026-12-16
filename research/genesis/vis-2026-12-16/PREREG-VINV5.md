# VIS-INV-5: learning *whether* to trust the other medium (an alignment gate) (pre-registered 12-17 00:40 KST)

VIS-INV-4: law knowledge helped REG (+0.16) and badly hurt RATE (−0.38). The gate must be learned from data the
system is allowed to see, never from the withheld test.

- **Gate:** for each relation and withheld operator, train experts with law-row weight w ∈ {0, 0.1, 0.3, 1.0} (w
  scales the law rows' loss; the visual rows are the same as VIS-INV-4).
  - Choose w by accuracy on a 10% validation split of the *visual training rows* (seen operators only; seed 81).
  - The withheld operator's test compositions are never used for the choice.
- **Arms:**
  - **gated:** the chosen w;
  - **vis-only:** w = 0;
  - **real:** w = 1, the VIS-INV-4 arm, retrained here so everything shares one schedule (4,000 steps).
- **Test:** the same 12 conditions and the same test compositions as VIS-INV-4 (seed 79), seeds 0/1/2.
- **Primary:**
  - (1) gated ≥ vis-only − 0.01 in at least 10 of 12 conditions (seed-averaged);
  - (2) on REG, gated > vis-only pooled per composition, sign test p < 0.01;
  - (3) on RATE, gated is not significantly worse than vis-only (sign test, p ≥ 0.05 or gated better).
- **Reported:** the chosen w per condition and seed.
