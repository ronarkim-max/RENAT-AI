# REC-4 prereg: does training on intermediate states make the observe–revise loop work? (12-14 23:35)
Direct follow-up to REC-3's rejection cause (distribution shift).
- Data: REC-2's 500 works + **two-step chains on 211 works (14000–14210; the generator stopped at 211 and this was fixed before measurement)**. 8 first edits × 3 second edits each; every intermediate state s1 becomes a training state with the graph parameters updated (sequential HER).
- Model: G-R4 (same architecture as G-R, trained on base and intermediate states).
- Test: the same 114 goals, budget of 3 renders.
  - (a) G-R4 closed loop.
  - (b) G-R4 open-loop top-3.
  - (c) REC-2 G-R open-loop top-3 = 61.
- Verdict:
  - **Loop rehabilitated:** (a) > (b) with McNemar p < 0.05.
  - **Intermediate-state data effective:** (a) or (b) > (c), p < 0.05.
  - Otherwise rejected.
