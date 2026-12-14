# REC-1 prereg: graph-native recursive micro-intelligence vs strong baselines (12-14 18:40, before training)
First experiment of priority 1 in the redesign plan (CREATIVE_INTELLIGENCE_REDESIGN §4-1). Not LLM fine-tuning: the model reads the work graph directly.

## Hypothesis
A small network that runs one shared block recursively, reading the Table work graph (nodes, modules, parameters, connections) together with the intent, can make single-shot edits **better than the LLM student (16/180) and the GNN planner (20/180)** with a few-MB model and millisecond inference. Recursion (TRM/HRM-style latent refinement + deep supervision) beats a non-recursive network at the same compute.

## Data (new seeds; not shared with any test)
- Works 9000–9599. Each work: base render + 24 single-parameter edits at fixed bins (×2^b, b ∈ {−2, −1, +1, +2}).
- **Hindsight relabeling:** every edit is labeled with the WM-3 judge for **all 6 intents** (SOAR/HER-style). Seeds 9500–9599 are the validation set (early stopping and hyperparameters).
- Labeled edit pairs: about 14,400 × 6 intents. Cost: about 2 CPU hours of rendering (measured and recorded).

## Models (the same features and the same training data)
- **R (recursive):** node encoding (module embedding + log-scaled parameters + domain), one shared message-passing + node GRU block run **T=8 times**; latent z (per node) plus a global y. Deep supervision at every step; outputs logits over candidate edit × bin × intent.
- **F (non-recursive control):** 8 separate layers, same compute (more parameters).
- **B1 tabular:** ExtraTrees (module, parameter, bin, intent, simple graph statistics such as degree and upstream/downstream modules).
- **B2 prior:** per-intent success rate of (module, parameter, bin) on the training set (frequency heuristic).
- Historical reference: GNN planner 20/180 and LLM student 16/180 (original set); on the holdout, the planner from the holdout KEY and Gemma base/student as they are measured.

## Evaluation (primary = new holdout 8000–8029, 180 items; secondary = original 6000–6029)
- **Neural network alone:** top-1 single-shot edit → render → judge. Success / 180.
- **System, budget K=4:** render-verify the top 4 and keep the best. Compared with planner top-K and random-K at the same render budget.
- Cost: parameter count, training time (CPU), inference ms.

## Verdict
- **Recursive graph intelligence confirmed:** R top-1 > GNN planner one-shot on the holdout (McNemar p < 0.05) **and** R > F (same compute, p < 0.05 or at least +3 items).
- **Graph policy effective:** R or F > planner but no R/F difference, meaning the recursion effect is unconfirmed.
- **Rejected:** below the planner, or not better than B1/B2 (in that case the network adds nothing over the heuristic).
