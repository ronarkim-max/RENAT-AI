# VIS-INV-3: relation-level transfer (a relational expert over within-medium ranks) (pre-registered 12-16 23:32 KST)

VIS-INV-2 showed that a shared *token* carries little. This test shares a **relation**: how the regularity of a
composition follows from the regularity of its two parts and the operator.

## Shared relational expert (RENAT's own small network)
- **Input:** the two parts' within-medium percentile ranks on the shared measurement, plus the operator (one of 6;
  both media use a, b, add, sub, mul, max) and the post-variant s (one of 3).
  - Law irregularity: spectral entropy (descriptor index 1).
  - Visual irregularity: −autocorrelation peak (descriptor index 1, negated).
  - **The agent supplies this correspondence**, and says so. What is tested is whether *how to realise* the relation
    transfers, not whether the system discovers the correspondence.
- **Output:** the result's level (regular / somewhat / irregular). A 3-layer MLP of 64 units.
- **Training:** law rows (all levels) plus visual rows **without irregular**, 4,000 steps, seeds 0/1/2.

## Arms (the expert reranks the same visual proposer's 500 candidates; budget 100)
- **REL-real:** law labels real.
- **REL-shuf:** the law rows' regularity labels permuted.
- **REL-vis:** visual rows only; the irregular class is never seen.
- **No rerank:** the VIS-INV-2 vis-only proposer alone.
- **Proposer:** the VIS-INV-2 VIS-only model of the same seed for every arm, so only the expert differs.
- **Score:** P(irregular) from the expert × the proposer's own order (rank product).

## Test
- The same 27 wishes as VIS-INV-2, 2 search seeds.
- **Primary:** REL-real > REL-shuf and REL-real > REL-vis, pooled sign tests p < 0.05.
- **Reported:** the share of tried compositions that measure irregular.
