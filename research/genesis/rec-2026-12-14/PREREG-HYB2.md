# HYB-2 prereg: continuous, multi-parameter goals: does neural structure choice + numerical tuning beat discrete enumeration? (12-15 10:55, before measurement)
HYB-1 was rejected on goals built from single edits on the discrete grid, which favours discrete enumeration by construction. User directive (12-15 08:30 §6): keep the HYB-1 failure on record, and re-test with genuinely multi-step goals, separated from grid-favouring goals.

## Goals (new test, `rec2.py maketest-cont`, seed 61)
- Works: the REC-2 holdout works 8000–8029 (`var/wm3-hold-act` KEY).
- Each hidden edit changes **two parameters jointly** at **off-grid continuous values**:
  - positive parameters: ×2^b, with b ~ U(−2, 2) and at least 0.25 octave from every grid point;
  - parameters at 0: a range position at least 0.08 from every grid fraction.
- Goal = the achieved features (pick_goal), with the same reachability, level and triviality filters as REC-2. Up to 6 goals per work.
- No single discrete edit contains the exact answer. Single edits may still land within tolerance; that is part of what is measured.

## Arms (the same G-R model `var/rec2-R`, 24 renders per goal, same code as HYB-1)
- (a) network discrete top-24;
- (b) network picks 2 parameters + CMA (8 × 3);
- (c) CMA over all parameters;
- (d) random 24 single edits;
- (e) **adaptive**: network top-8 discrete first; only if unsolved, CMA on the 2 picked parameters for 2 more generations (8 × 2). Total ≤ 24.

## Verdict (McNemar, item-level, two-sided)
- **Continuous fusion confirmed:** (b) > (a), p < 0.05.
- **Computation choice confirmed:** (e) ≥ max(a, b) − 2 items on this test, **and** (e) on the HYB-1 grid test (re-run, arm e only is new) ≥ (a) − 2 items. That is, one procedure is near the best on both problem types.
- Otherwise each part is recorded as rejected. The HYB-1 numbers are not changed.
