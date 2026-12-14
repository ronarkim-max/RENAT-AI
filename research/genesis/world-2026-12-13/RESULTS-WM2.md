# WM-2 results (12-13 22:15): cross-work graph world model — leap not confirmed (partial on brightness)

Data:
- 2,115 procedural works, Table native primitives, 15 s each.
- Training: seeds < 1480 plus 2000–3514 (1,995 works). Test: 1480–1599 (120 unseen works, 360 edits).
- Renders became 7.5× cheaper with `render_fast.ts` and cheaper again with `render_batch.ts`.

## 1. Prediction (unseen works)

| Model | level R² | brightness R² (log) | Δlevel r / sign | Δbrightness r / sign | Δevents r / sign | Δlevel-range r / sign |
|---|---|---|---|---|---|---|
| **G (graph net, ours)** | **0.233** | **0.793** | **0.576 / 0.735** | 0.399 / **0.707** | **0.337 / 0.556** | −0.015 / 0.525 |
| bag + ExtraTrees | 0.120 | 0.519 | 0.446 / 0.590 | **0.492** / 0.480 | 0.153 / 0.415 | −0.004 / 0.450 |
| bag + MLP | −0.003 | 0.366 | 0.487 / 0.684 | 0.280 / 0.602 | 0.102 / 0.526 | 0.065 / **0.625** |

- G wins on both Δr and sign for 2 of the 4 main features (level, events). Brightness is mixed (r lower than ExtraTrees); level range is unpredictable.
- Data scaling from 480 to 1,995 works was small: brightness R² 0.67 → 0.79, level 0.14 → 0.23.
- The bottleneck is representation and supervision, not data volume.

## 2. Zero-map planning (8 unseen works × 4 targets; 12 renders vs 189 random renders)

| Target | WM-2 wins / losses / ties vs random-189 |
|---|---|
| Brighter | **5 / 3 / 0** (e.g. 5,999 Hz vs 1,099; 3,103 vs 1,837) |
| Level movement | 2 / 4 / 2 |
| Wider | 0 / 5 / 3 |
| Rising brightness | 1 / 7 / 0 |

- ≥ random-189 on 13 of 32 cases (41%).

## Pre-registered verdict: leap not confirmed
- Prediction criterion: 2 of 4 features (needed 3). Planning criterion: 41% (needed 50%).
- Same-budget comparison: WM-2 ≥ random-12 on 21 of 32 cases.
- Positives:
  - With **no per-work map at all**, brightness on unseen works gives 5 wins with 12 renders. WM-1 needed about 180 renders per work for this.
  - G's Δ sign accuracy is 0.71–0.74 (level, brightness).
- Cause and next step (WM-2b, pre-registered, data collection in progress):
  - Width, level movement and slow trends depend on the dynamics of modulation chains, and global summary labels supervise them too weakly.
  - **Use the per-node output signals that one Table render returns (`render_nodes.ts`) as dense supervision.**

## WM-2b: dense node-level supervision ablation (12-13 23:00, same 600 works / split / 150 epochs / seed)

| | level R² | level-range R² | brightness R² | Δ sign: level / range / brightness / events |
|---|---|---|---|---|
| G (no node loss) | −0.001 | −0.035 | 0.640 | 0.718 / 0.600 / 0.667 / 0.550 |
| G+N (node loss) | 0.084 | 0.191 | 0.592 | **0.795** / 0.525 / 0.642 / 0.556 |

- **Pre-registered verdict: rejected.**
  - Δ sign improved on 2 of 4 features (level, events); 3 were required.
  - Mean absolute R² is lower because of a brightness-slope outlier.
- Absolute R² for level and level range did improve (+0.09 / +0.23), so node supervision carries signal about levels.
- Lesson:
  - A single global readout and a node loss are not enough at this scale (600 works).
  - Next candidates: (a) sign / ranking loss over pairs instead of regression; (b) node signals as temporal sequences (windowed features) instead of scalars; (c) more works.
- Opportunity-cost judgement:
  - The cross-work world model (WM-2 line) has not reached a leap.
  - The **per-work map + active search (WM-1b, a confirmed leap)** is the immediately usable causal engine, and Gemma-4-E4B (causal graph 0.985) reaches that layer through intent.
  - The next cycle's priority moves to fusion and connection.

## WM-2c (direction loss): rejected (12-14 12:40)
The same 120 test works, 360 edits, and comparison against the final WM-2 GNN.

| Feature | Δ sign accuracy, WM-2 | Δ sign accuracy, WM-2c | Absolute R², WM-2 | Absolute R², WM-2c |
|---|---|---|---|---|
| level_db | 0.735 | 0.726 | 0.233 | −0.196 |
| level_range_db | 0.525 | 0.600 | 0.018 | −0.642 |
| bright_hz | 0.707 | 0.691 | 0.793 | 0.559 |
| events_per_s | 0.556 | 0.591 | 0.113 | −0.811 |

- Only 2 of the 4 main features improved; the threshold was 3. Absolute R² fell by 0.23–0.92, far past the 0.05 allowance. **Rejected.**
- Interpretation: the direction loss distorts the absolute scale (weight 1 is too strong, and Δ is learned as relative ordering only). Better direction sense is bought with a broken absolute map, so this does not help the planner.
- The search planner keeps the WM-1b per-work map.
