# INV-9: test-time learning from the network's own attempts (wake–sleep within one wish) (pre-registered 12-16 22:18 KST)

The INV-7 practice effect drowned in retraining variance. INV-9 internalises experience **within the task**, as
ARC test-time training and DreamCoder's wake–sleep loop do: every simulated attempt becomes a hindsight-labelled row,
and the proposer's weights are updated before its next proposals. The gain, if any, is in the network's weights, not
in an external verifier or the search.

## Protocol (per wish; the same total simulation budget of 100)
- **INV4 (control):** propose 100 at once, simulate in order.
- **INV9:** 4 rounds of 25.
  - Each round: propose 25 (excluding ones already tried), then simulate.
  - Every accepted attempt is added as a row (its own measured categories) to a per-wish buffer.
  - Then 30 AdamW steps (lr 5e-4) on batches of 64: half from the buffer, half from a fixed random replay sample of
    the INV-4 training data (against forgetting).
  - The weights are reset to INV-4 before every wish, so no test information carries between wishes.
- **Excluded from the buffer:** rows whose measured combination is the wished one (they end the search anyway).
  Nothing from other test wishes is ever used.

## Test (seed ensembles, per F-044)
- **Sets:**
  - strict 30: model seeds 0/1/2 × 3 search seeds;
  - unseen 8: × 5 search seeds.
- **Primary:** INV9 > INV4, pooled sign test p < 0.01 on the strict 30 **and** p < 0.05 on unseen 8.
- **Reported:** compute per wish (fine-tuning seconds included). The cost is charged to INV9.
- **Amendment 22:21, before any INV-9 result:** fine-tuning the whole network took about 1.1 s per step on the
  loaded sandbox, which was infeasible. The **part embeddings are frozen** (computed once per wish) and only the
  wish-conditioned heads (q1, q2, h3) adapt, at about 13 ms per step. Everything else is unchanged.
