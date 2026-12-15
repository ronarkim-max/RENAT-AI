# SYN-1b prereg: fixing predictor exploitation in render-free search (12-15 15:00)
Written **after seeing SYN-1 interim numbers**: 54/100 targets, lat8 ≈ evo8 and worse than retr8. The m1 test set is therefore not reused as primary. New test: generation seed **778** (new programs).

## Diagnosis (hypothesis)
- Evolution inside the learned space moves to programs the predictor scores highly but that sound different: classic surrogate exploitation.
- The predictor was trained with random in-batch negatives only, so it never learned fine distinctions between **near-miss programs**.

## Changes
1. **Data:** 20 k neighbourhood rows (`gen.py` nb mode: base + 3 mutants per group, seeds 2001–2004) added to the 25 k random rows.
2. **Training (m2):** group batching, so mutants of the same base are hard negatives for each other.
3. **Search:**
   - **tr8 (trust region):** the 8 nearest remembered programs are each improved locally (30 mutants of 1–2 mutations, predictor-scored); a mutant replaces its anchor only if the predictor prefers it.
   - **hyb8:** 4 nearest + 4 from the global latent search.

## Arms (100 targets, seed 778; MSS, Wilcoxon two-sided)
retr8, tr8, hyb8, lat8 (all with m2) and evo64.

## Verdicts
- **Local model-guided improvement beats memory:** tr8 < retr8, p < 0.05.
- **Hard negatives fix global search:** lat8(m2) < evo8 baseline level, i.e. lat8 < retr8 is no longer reversed. Reported as lat8 vs retr8, p.
- **Efficiency:** the best 8-render arm ≤ evo64 (≥ 8× renders).
- Each criterion fails or holds separately. SYN-1 (m1) is recorded under its own prereg regardless.
