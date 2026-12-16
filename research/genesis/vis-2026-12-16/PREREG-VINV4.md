# VIS-INV-4: does operator knowledge transfer across media? (pre-registered 12-17 00:28 KST)

VIS-INV-3/3b gains came from within-medium ordinal structure. This design makes the visual data unable to reveal the
answer: **one operator is withheld entirely from visual training**, so how that operator combines the parts' relation
levels can only come from the law medium, where it is common. Both media share the operator set
(a, b, add, sub, mul, max) and post-variants (3).

- **Relations:** REG and RATE (the VIS-INV-3/3b rank features).
- **Withheld:** each of the 6 operators in turn, giving 6 × 2 = 12 conditions. In each, every visual row with that
  operator is removed from expert training.
- **Arms per condition:** experts trained as in VIS-INV-3 (4,000 steps, seeds 0/1/2).
  - **real:** visual rows minus the operator, plus all law rows with real labels.
  - **shuf:** the same, with the law relation labels permuted.
  - **vis:** visual rows minus the operator only.
- **Test (no search; direct, high power):** relation-level accuracy on held-out *visual* compositions with the
  withheld operator. These are 5,000 fresh random visual compositions per condition (seed 79), never trained on.
- **Primary:**
  - pooled over the 12 conditions × 3 seeds, a paired comparison per composition (real correct vs shuf correct), sign
    test p < 0.01;
  - **and** real ≥ shuf in at least 9 of 12 conditions (seed-averaged).
- **Reading if it passes:** composition-rule knowledge learned in the law medium predicts what an operator does to a
  relation in pictures, where the visual data never showed it. This is cross-media transfer of *relational operator
  knowledge*.
