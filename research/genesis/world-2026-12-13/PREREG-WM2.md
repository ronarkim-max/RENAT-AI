# WM-2 pre-registration: cross-work graph world model (RENAT-native weights) (12-13 18:10, before measurement)

## Why
- WM-1 needed a single-edit map of about 180 renders per work. It does not generalize across works.
- User directive (12-13 17:24): generalize world models across works and media, and internalize what search finds into the network.
- External evidence:
  - DX7-GNN / FM-SynAPSE (DAFx 2026): a GNN whose message passing imitates signal routing generalizes to unseen synth topologies. Operator-swap augmentation is essential. The authors name extension to modular synthesis with heterogeneous nodes as open.
  - Neural proxies for synthesizers (Combes et al. 2025).
  - Blind estimation of audio processing graphs (Lee et al.).
- Our extension:
  - Heterogeneous modular graphs: 14 Table primitive types, ports as edge types.
  - Real Table renders as labels.
  - Causal edit deltas as a second target.
  - Use for planning on unseen works.

## Data
`scripts/wm2_data.py`:
- 600 procedurally generated works (`random_patch.ts`, seeds 1000–1599), 15 s each with 5 s summary windows (amended 18:00 before any model was fit: the 30 s pilot ran at < 1 work/min; the 14 pilot works are discarded).
- Per work: base render plus 3 random single-parameter edits (whitelisted audible parameters). Labels are the 7-feature sound summary.
- Split by work: seeds < 1480 train, ≥ 1480 test (120 unseen works). The split is fixed now.

## Models
- **G (graph net):**
  - Node = module one-hot + encoded parameters + enum one-hots.
  - Directed message passing along signal edges, with the destination port as edge type; 4 rounds; GRU update.
  - Readout: attention pooling + output node.
  - About 0.2M parameters, CPU training.
- **B1:** mean predictor.
- **B2:** bag-of-modules + parameter statistics MLP (no topology).
- **B3:** ExtraTrees on B2 features.

## Measurements (test works only)
1. Absolute sound-feature R² per feature.
2. Edit deltas: Pearson r between predicted and real Δ, and sign accuracy where |real Δ| exceeds a threshold (level 0.5 dB, brightness 50 Hz, events 0.1/s, L/R corr 0.005, level range 0.3 dB).
3. **Zero-map planning on 8 unseen works:**
   - G-guided search (candidates scored by G, no map renders), then 3 rounds × 4 real renders per target, active as in WM-1b with G as the prior instead of the map.
   - Targets: WM-1 level movement / brighter / wider / rising brightness with level constraints.
   - Compare with equal-render random search (12 renders) and with random search of 189 renders.

## Verdict (fixed now)
- **Leap confirmed:** G beats B2/B3 on Δ sign accuracy and Δ r for ≥ 3 of 4 main features (level, level range, brightness, events), **and** zero-map planning with 12 renders ≥ random-189 on ≥ 50% of (work × target) cases.
  - That is ≥ 15× fewer renders than WM-1b for comparable gains.
- **Partial:** G is better at prediction but planning falls short.
- **Rejected:** G ≤ B3; topology does not help at this scale.

## Integrity and fusion
- No locked evaluation material is involved.
- Renders always come from Table, so there is no duplicate engine.
- G is RENAT's own initialized weights (L4–L5 lineage).
- Next step if confirmed: distill the planner's verified (intent, work) → ops decisions into the RENAT policy model (expert iteration; cf. AlphaZero-style search distillation and MCTS + ORPO internalization in creative generation).

## Amendment (12-13 18:05, before any fit on the test split)
- `scripts/table/render_fast.ts` skips render_wav.ts's second loudness pass. The audio is byte-identical (verified with cmp), and a render is **7.5× faster** (5.8 s → 0.77 s for a 15 s work).
- Because data became cheap, **seeds 2000–3999 are added to training**. The test split (1480–1599) is unchanged.
- The final model is trained on seeds < 1480 plus 2000–3999.

## WM-2b addendum (12-13 21:30, before measurement): dense node-level supervision
- Finding: one Table render returns every node's output signal (Session engine `render(...).nodes`; Table's own `sensitivity` tool uses the same path).
- `scripts/table/render_nodes.ts` records each node's Table `signalFeatures` (rms dB, crossings, pitch, mean) for the same procedural works (seeds 1000–1599, same split) → `var/wm2n.jsonl`.
- Ablation (same data, epochs and seed): G (global + delta loss) vs G+N (plus per-node loss, NODE_W = 1).
- Verdict:
  - Dense supervision adopted if G+N beats G on test Δ sign accuracy for ≥ 3 of the 4 main features and on mean absolute R².
  - Otherwise rejected (kept as a record).
- Background: dense intermediate supervision (as in physics simulators learning per-particle states) — the hypothesis is compositional generalization.

## WM-2c addendum (12-14 12:05, before measurement): direction loss for causal deltas
- Same data, split, epochs (120) and seed as the final WM-2 model, plus a logistic loss on the sign of each Δ (SIGN_W = 1).
- Adopted if Δ sign accuracy improves on ≥ 3 of the 4 main features and absolute R² does not drop by more than 0.05 on any of them. Otherwise rejected.
