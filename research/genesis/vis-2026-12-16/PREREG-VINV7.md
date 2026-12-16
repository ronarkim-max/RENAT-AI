# VIS-INV-7: RENAT discovers cross-media correspondences itself (pre-registered 12-17 01:42 KST)

VIS-INV-6's gate separated the one real correspondence from five nominal ones. Here the agent proposes nothing; the
search does.
- **Candidates:**
  - every law key (6: pace, regularity, memory, gain, step, drift, each on its own descriptor) × every visual key
    (6: density, regularity, orientation, symmetry, scale, edges, each on its own descriptor) × 2 directions;
  - 72 candidates, scored by the zero-shot agreement gate (law-only expert per law key, seed 0; 20,000 visual rows;
    accuracy minus majority).
- **Known pair excluded from the success count:** P1 (law regularity ↔ visual regularity, direction "irregular high").
- **Test:** the top 3 remaining candidates by gate. Each gets the VIS-INV-6 transfer measurement (6 withheld
  operators × seeds 0/1, 3,000 test compositions each).
- **Primary:** at least one of the top 3 has transfer > +0.05 **and** gate > 0.05.
- **Also reported:**
  - P1's rank among the 72 (a sanity check: it should be near the top);
  - the full gate table.
