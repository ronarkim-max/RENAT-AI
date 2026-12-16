# VIS-INV-6: can RENAT tell which cross-media correspondences are real before relying on them? (pre-registered 12-17 01:06 KST)

VIS-INV-4/5: transfer helps when a correspondence is real (REG) and hurts when it is nominal (RATE), and seen-operator
validation cannot tell them apart. Proposed signal: **zero-shot agreement**. An expert trained on law rows only, with
no visual training, predicts the visual relation level of visual rows. If the mapping rank → level is shared, it
predicts above chance; if not, it does not.

## Candidate correspondences (agent-proposed; deliberately mixed: some plausible, some nominal)
Each maps a law key to a visual key, with both ranked ascending on one descriptor.

| pair | law key (descriptor) | visual key (descriptor) |
|---|---|---|
| P1 | regularity (entropy) | regularity (−autocorrelation) |
| P2 | pace (peak) | scale (radial centroid) |
| P3 | memory (a100) | regularity (+autocorrelation peak: long ↔ periodic) |
| P4 | gain (gain) | density (mean) |
| P5 | drift (drift) | edges (hardness) |
| P6 | regularity (entropy) | density (mean) |

Label orders: law gain down < loose < up and drift down < none < up; visual levels in their natural order.

## Gate score (computed with no visual training and without the withheld test)
- Accuracy of a law-only expert (4,000 steps, seed 0) on 20,000 visual training rows, all operators, minus the
  majority-class rate of those rows.

## Transfer (VIS-INV-4 protocol, reduced)
- For each pair: withhold each operator in turn; train real (visual minus operator, plus law) and vis-only; seeds 0
  and 1. Measure accuracy on 3,000 held-out visual compositions with that operator (seed 79).
- Transfer = mean(real − vis-only).

## Primary
- (1) Spearman ρ(gate score, transfer) > 0.6 across the 6 pairs;
- **and** (2) the sign rule "use the law medium only if gate score > 0.05" is right about the sign of transfer for at
  least 5 of 6 pairs.
