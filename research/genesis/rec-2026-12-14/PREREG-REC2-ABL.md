# REC-2 ablation prereg: what produces the G-R result? (12-15 00:10, before measurement)
Same data (rec-all, 500 training works), same 20 epochs, same HER, same 114 holdout goals, top-1.
| Arm | Difference |
|---|---|
| G-R (done) | recursive shared block, message passing on the graph |
| G-F (done) | non-recursive, 8 layers |
| **NE** | same recursive block, **all graph connections removed** (nodes only + global mean pooling) |
| **LOCAL** | connections removed **and** global pooling removed — the node's own embedding + its parameters + goal/observation only (non-graph) |
| **ET** | strong supervised non-graph baseline: ExtraTrees (module, parameter, value, bin, simple degree/upstream summary, observation, goal), same HER episodes |
Interpretation (McNemar, p < 0.05):
- G-R > NE → **the graph connections (topology) matter**. G-R ≈ NE → the topology contribution is unconfirmed.
- NE > LOCAL → whole-work context (pooling) matters.
- G-R > ET → the neural representation adds value over a strong tabular model.
