# INV-13: planning in behaviour space — an abstract combination model, then grounding (pre-registered 12-17 04:05 KST)

A change of representation, not a variant. Parts are abstracted to their **behaviour signatures**: the 6 measured
categories of each part on its own, of which there are 114 distinct ones among 1,061 parts.
- **Combination model:** a network learns how an operator combines two behaviours,
  P(result key k | signature A, signature B, a, b, o, s), with six 3-way heads. It is trained on the INV-4 hindsight
  rows (the same exclusions; the unseen-8 conjunctions never appear as results).
  - Its inputs are behaviours, not part identities, so it can generalise compositionally, key by key.
- **Planner:** score every abstract plan (114 × 114 signatures × a, b × 6 ops × 3 scales ≈ 935 k) by the product over
  keys of P(wish_k).
- **Grounding:** take the top plans; for each, draw a concrete part pair with those signatures (seeded), avoiding
  repeats. Simulate in plan order up to budget 100.
- **Training:** 3 seeds (0/1/2) of the combination model; 3 grounding seeds per wish.
- **Arms:** INV13 vs INV4 (the g/g-s1/g-s2 proposers) and INV8 (the full pool reranked by the own forward model). On
  unseen 8: 3 model seeds × 5 search seeds. On strict 30: × 3.
- **Primary:** INV13 > INV4 on unseen 8, pooled sign test p < 0.05.
- **Secondary:** INV13 vs INV8; the strict set; the combination model's held-out per-key accuracy.
