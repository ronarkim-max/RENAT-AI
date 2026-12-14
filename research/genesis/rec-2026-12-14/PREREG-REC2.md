# REC-2 prereg: goal-conditioned edits — "make this sound feel like that" (12-14 21:40)
REC-1's single-intent tasks (brighter or darker...) could be solved by a direction prior. REC-2 demands **target values that depend on the work's current state**, so a static prior is structurally weak.

## Task
- Input:
  - the work graph;
  - the **base observation** (8 features from the base render: level, level change, brightness, brightness slope, event density, stereo correlation, …);
  - the **goal** (a target value for 2 features, e.g. "brightness 2,300 Hz, keeping level change at 1.5 dB").
- Output: 1 parameter edit (revised before measurement; 2-edit goals are deferred to REC-3).
- Success: each goal feature within tolerance (brightness ±12%, level change ±1 dB, stereo correlation ±0.05, event density ±20%), and level within ±2 dB.
- **Goal sampling (test):** on each holdout work (8000–8029), render hidden random **single-parameter** edits (fixed bins, revised before measurement: the model outputs single edits) and take the features they achieved as the goal (guarantees reachability). The hidden edits are never shown to any model.
- Training (HER): the achieved features of every edit in REC-1/1b become goals (goal = achieved). Training works are 9000–12999 only.

## Comparison (same data)
- **G-R:** recursive GNN + base observation + goal embedding.
- **G-F:** non-recursive.
- **B-dir:** a direction-aware prior (the parameter with the best success rate for the sign needed by each goal feature) — the strongest heuristic.
- B-rand: random.
- Also, the GNN planner (WM-2 + search) and the WM-1b per-work map at the same render budget, as a system comparison.

## Verdict
- **Goal-conditioned graph intelligence confirmed:** G-R or G-F > B-dir on the holdout, McNemar p < 0.05.
- Recursion effect: G-R > G-F, p < 0.05.
- Otherwise rejected (recorded as is).
