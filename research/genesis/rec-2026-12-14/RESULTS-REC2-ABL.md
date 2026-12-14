# REC-2 ablation results: the cause of the gain is not the graph (12-15 01:25)
Same data (500 works), same 20 epochs, same 114 holdout goals, top-1.
| Arm | Top-1 | Top-4 |
|---|---|---|
| G-R (recursive, message passing) | 44 | 66 |
| G-F (non-recursive, 8 layers) | 39 | 62 |
| **NE (all graph connections removed)** | 42 | 67 |
| **LOCAL (connections and global pooling removed; per-parameter only)** | **46** | **72** |
| ET (ExtraTrees, strong supervised tabular) | 35 | 44 |
| B-dir (average-effect table) | 27 | 61 |
- McNemar tests:
  - G-R vs NE: 13:11, p = 0.84.
  - NE vs LOCAL: 10:14, p = 0.54.
  - G-R vs LOCAL: 14:16, p = 0.86.
  - LOCAL vs ET: 15:4, **p = 0.019**.
  - LOCAL vs B-dir: 27:8, **p = 0.002**.
  - G-R vs ET: 15:6, p = 0.078.
- **Conclusions (the actual cause):**
  1. **Graph connections (topology) and whole-work context contribute nothing measurable.** LOCAL, which sees only the node and its parameters plus observation and goal, scores as well as or better than G-R.
  2. The gain comes from **non-linear neural conditioning of (module, parameter identity, current value) × (current observation, goal)**. That is better than a strong tree model (ET, p = 0.019) and an average-effect table (p = 0.002).
  3. So REC-2's "graph intelligence" claim is **corrected to "conditioned effect intelligence"**. G-R's lead is not because of graph reasoning. This task did not require topology, so graph and recursive architectures cannot be told apart on it.
- **Next (where structure must matter):**
  - REC-5 tasks where topology determines the answer by construction: role/path references ("the voice going to the left channel", "the source before the reverb"), interactions between parameters on the same path (series filters, mixing ratios), and structural edits (connect/disconnect).
  - The prereg will first verify that LOCAL fails there by construction. Representations that keep ports, types and direction (port-pair edge embeddings and signal domains) will be compared there.
