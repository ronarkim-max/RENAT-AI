# REC-3 prereg: closed-loop observe → revise vs open-loop top-K at the same render budget (12-14 22:55)
- The same G-R model (REC-2) and the same 114 goals. Budget: 3 renders.
- **Closed loop:** propose → render → observe; if success, stop. If closer to the goal, accept the move (update the graph parameters and the observation), otherwise reject it; re-propose from the new state (cumulative edits allowed, up to 3 parameters).
- **Open loop:** render the REC-2 top-3 and pick the best (reuse REC-2 eval results; top-K at K=3).
- Verdict: **closed loop > open loop (McNemar p < 0.05) → "the observe–revise loop adds intelligence"**; otherwise rejected.
