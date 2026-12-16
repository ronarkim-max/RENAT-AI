# VIS-INV-3b results (12-17 00:28 KST): replication on RATE fails. Law-specific knowledge transfer is not supported

Prereg: `PREREG-VINV3b.md` (00:16). Data: `bench3b.json`, `bench3b-summary.json`, `tests2b.json` (107 realisable
fine-scale combinations; the first 30 were used).

| arm | exact (of 180; seeds 0/1/2) | share of tried compositions that measure fine |
|---|---|---|
| no rerank | 82 (25/24/33) | 8.4% |
| REL-real | 108 (35/34/39) | 18.8% |
| REL-shuf | **111** (37/34/40) | 19.2% |
| REL-vis | 40 (12/10/18) | 4.7% |

- **Primary (real > shuf): not met.** 0:3, so real is not better.
- **Pooled with VIS-INV-3 (declared):** real vs shuf 14:8 over both relations, p = 0.29.
- **Conclusion across VIS-INV-2, 3 and 3b (stated plainly):**
  - The large gains of a relational expert over no rerank (+60% REG, +32% RATE) **do not depend on what the law
    medium knows**: shuffled law labels give the same gain.
  - What helps is the visual data's own ordinal structure (ranks plus operator for the levels it has seen) plus a
    non-zero prior for the withheld class supplied by *any* extra labelled rows. The expert then extrapolates along
    the rank to the unseen level.
  - That is a useful *within-medium* mechanism: relation-level, rank-based experts generalise to an unseen level of a
    relation. It is **not** cross-media knowledge transfer.
- **Where cross-media transfer could still come from:**
  - **(a)** Cases where the visual data cannot reveal the ordering, for example a non-monotone relation, or an
    operator whose effect on a relation is learned only in laws.
  - **(b)** Shared *dynamics*, not shared labels: a world-model latent (V-JEPA-style) in which law time-series and
    image-sequence changes live together.
  - **(c)** Tasks where the law medium has many examples of a composition rule (for example "max of two parts keeps the
    more irregular one") and the visual medium has almost none. That design isolates operator knowledge.
  - (c) is the cleanest next test, and it is pre-registered before running.
