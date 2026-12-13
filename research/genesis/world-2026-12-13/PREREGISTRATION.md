# WM-1 pre-registration: a tiny world model (surrogate) + search in place of LLM causal reasoning (12-13 11:50, before measurement)

## Why: leap hypothesis
- Existing results:
  - A2 critics (Claude and 4B) had ~0 effect on the level movement they intended (S-CAUSAL map).
  - Tiny specialist networks like TRM (7M) and VARC (18M) beat huge LLMs on structured problems.
  - Neural proxies for synthesizers (Combes et al., JAES 2025; synth-proxy) replace black-box synth parameter search with a neural approximation.
- Hypothesis: a **small model learned per work, from hundreds of Table renders (params → sound), plus search over it** finds edits that hit a target change more accurately than LLM reasoning or single-edit exploration.
  - Evaluation drops from 24 s per render to microseconds, so search can try **tens of thousands of configurations**.

## Data
- A/work (TC-01 piece 2): 480 random configurations, each changing 1–6 of 98 numeric parameters by ×0.25–×4 on a log scale.
- Rendered by the Table's own engine; sound summary is 7 features over 10 s windows (`scripts/world_data.py`, seed 0).

## Measurement
1. **Prediction:** 5-fold held-out R² for ridge, ExtraTrees, HGB and MLP.
2. **Planning (4 targets, with constraints):**
   - Level movement up, keeping level within ±2 dB.
   - Brighter, keeping level within ±1 dB.
   - Wider, keeping level within ±1 dB.
   - Brightness rising over time, keeping level within ±2 dB.
   - 20k candidates searched on the surrogate; the top 3 are **verified with real renders**.
3. **Baselines (equal or larger real-render cost):**
   - (a) Exhaustive single-edit search: the best single edit in map-A's 177 renders.
   - (b) The best configuration that meets the constraints among the 480 training renders (pure render search).
   - (c) The A2 critic edits (C-claude r1–r3, C-renat r2–r3), as measured.

## Verdict (fixed in advance)
- **Leap confirmed:**
  - The verified surrogate pick meets the constraint and beats both baselines (a) and (b) on ≥ 3 of the 4 targets.
  - On the level-movement target, the gain is ≥ 2× baseline (a).
- **Partial:**
  - R² ≥ 0.7 but planning is no better than (b): useful as a prediction tool only.
- **Rejected:**
  - R² < 0.5: a per-work surrogate isn't viable at this data scale.
- **Generalization (next step, outside this pre-registration):** a cross-work surrogate (graph neural net / Table digest encoder). Fusion path: Table capability ABI → RENAT world-model layer.

## WM-1 result and WM-1b addendum (12-13 13:50; WM-1 numbers in RESULTS.md, WM-1b registered here before running)
- WM-1 verdict: **Partial** (R² ≥ 0.7 on the main features, but the surrogate pick beats render search (b) on only 1 of 4 targets).
- Cause, from the measurements:
  - One-shot random candidates (≤ 4 parameters).
  - Prediction error at the extremes, where level constraints are violated.
- **WM-1b (active loop, the standard Bayesian-optimization pattern):**
  - Start from map rows only (177; world rows not used).
  - Per target, 3 rounds × 4 renders = 12; 48 in total.
  - Each round:
    - Candidates: 20k random (1–6 parameters) plus 5k local perturbations of the current best rendered configuration.
    - Model: Hybrid (map prior + residual trees on the active rows).
    - Render the top 4 by predicted gain that meet the predicted constraint.
    - Add them to the training data.
- **Comparison (equal render budget):** best rendered result from WM-1b (177 + 12 per target) vs the best of the first 189 random renders, and vs all 480.
- **Verdict:**
  - Leap confirmed if WM-1b ≥ random-189 on ≥ 3 of 4 targets and > random-480 on ≥ 2.
  - Otherwise the surrogate is kept for prediction only.

## WM-1c addendum (registered 12-13 14:25, before running): side-effect-free ("isolated") targets
- Targets: change one of level movement, brightness, width or density; keep the other main features within tolerance:
  - level ±1 dB
  - level range ±0.5 dB
  - brightness ±60 Hz
  - events ±0.2/s
  - L/R correlation ±0.01
- Same WM-1b procedure (177 + 12 renders per target).
- Comparison: the best of the 480 random renders and of the first 189 under the same constraints; the map single edit.
- Verdict: the WM-1b criterion (≥ random-189 on ≥ 3/4 and > random-480 on ≥ 2/4).
