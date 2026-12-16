# VIS-INV-3 results (12-16 23:48 KST): relation-level transfer. Primary not met (real vs shuffled p = 0.064); clear relational gain

Prereg: `PREREG-VINV3.md` (23:32). Code: `scripts/vis/vinv3.py`. Data: `bench3.json`, `bench3-summary.json`.
- **Setup:** the same 27 wishes (visual, regularity = irregular) as VIS-INV-2, 2 search seeds, 3 training seeds. All
  arms share the same VIS-only proposer; only the reranking expert differs.

| arm | exact (of 162) | share of tried compositions that measure irregular |
|---|---|---|
| no rerank | 47 | 0.96% |
| **REL-real** (law relation knowledge) | **75** | **1.96%** |
| REL-shuf (law labels permuted) | 66 | 1.74% |
| REL-vis (irregular never seen) | 16 | 0.30% |

- **Per seed (none / real / shuf / vis):** 11/24/23/2, 21/31/27/9, 15/20/16/5. Real is highest in every seed.
- **Sign tests:**
  - real > vis-only: 59:0, p = 3e-18;
  - real > no rerank: 30:2, p = 2e-7;
  - **real > shuf: 14:5, p = 0.064.**
- **Primary (real > shuf and real > vis, both p < 0.05): not met**, because real vs shuf misses (p = 0.064).
- **Reading:**
  - **(1)** A relational expert trained with law data lifts success on a visual problem class it never saw from 47 to
    75 (+60%).
  - **(2)** Most of that lift (to 66) also comes from *shuffled* law labels. What helps is mostly that the expert
    learns the irregular class exists and how part ranks and operators relate in general. The *specific* law
    knowledge adds 9 more successes, which is not significant at this size.
  - **(3)** The vis-only control is degenerate: an expert that never saw "irregular" actively ranks it last (16).
    That comparison is not evidence of knowledge transfer and is not claimed as such.
- **Honest summary:**
  - Relation-level sharing (ranks + operator) moves much more than token sharing: VIS-INV-2's best was 59.
  - The claim that *law-specific* knowledge transferred is suggestive (14:5) but not established.
  - **Next:** more test wishes (another relation such as RATE, a larger exploration), so that real vs shuf has power.
    An effect of +9/162 needs about 3× the pairs.
