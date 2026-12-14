# REC-4 results: rejected — intermediate-state training narrows the loop's gap but the loop still does not beat open loop (12-15 02:15)
- Same 114 goals, budget of 3 renders. G-R4 = trained on 500 works plus intermediate states from 211 chain works (1,899 state rows).

| | Success |
|---|---|
| G-R4 closed loop | 62 |
| G-R4 open top-3 | **69** |
| G-R (REC-2) open top-3 | 61 |
| G-R (REC-2) closed loop (REC-3) | 54 |

- (a) closed loop vs (b) open loop: 2:9, p = 0.065 → **loop rehabilitation not confirmed** (the loop is still lower).
- (a) or (b) vs (c) G-R open top-3: 69 vs 61, 15:7, p = 0.13 → **intermediate-state data effect not confirmed** (it rises but is not significant).
- Reference: G-R4 loop 62 vs G-R loop 54 (20:12, p = 0.22). The loop's loss narrowed from −7 to −7 (vs top-3: −7 → −7, roughly the same); top-1 is 45 vs 44.
- **Verdict:** rejected under the prereg.
- **Interpretation:**
  - Observation and revision alone do not beat the "diversity" of looking at 3 candidates at once.
  - The loop helps only when the first attempt informs the next choice, and with single-parameter, single-edit-reachable goals, the first top-k candidates already contain the answer.
  - Long-horizon judgment and failure recovery will only show in **multi-step goals** (goals reachable only with 2–3 edits) — REC-6 candidate.
