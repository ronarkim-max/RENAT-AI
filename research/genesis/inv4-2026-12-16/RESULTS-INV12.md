# INV-12 results (12-17 03:08 KST): factorised per-key proposals. Rejected

Prereg: `PREREG-INV12.md` (02:28). Summary: `data/inv12-summary.json`.

| set | INV4 | INV8 (full pool, own ranking) | INV12 (per-key pools, own ranking) |
|---|---|---|---|
| unseen 8 (120) | 32 | 36 | 27 |
| strict 30 (270) | 122 | **154** (replicates INV-8) | 127 |

- **Sign tests:**
  - unseen: INV12 vs INV4 9:14; vs INV8 10:19;
  - strict: INV12 vs INV8 18:45 (p = 0.0009, worse).
- **Rejected.** Pools conditioned on one key at a time are full of compositions that satisfy that key and violate the
  others, and the per-key forward model cannot pick out the rare conjunction among them.
- INV-8's strict-set gain over INV-4 **replicated** with an independent retrain: 154 vs 122.

## Law line, status after INV-5 to INV-12 (eight designs, all pre-registered)
- **Network-side gain that holds:** RENAT's own forward model reranking (INV-8). It gives +26% on near-distribution
  wishes and has replicated.
- **No design has moved the unseen-conjunction set** (about 25–36 of 120 throughout).
  - Ruled out:
    - more or curated parts, with and without retraining;
    - test-time learning;
    - factorised proposals;
    - Table's verifier.
  - Reachability is not the limit.
- **This line is paused** per the 22:02 directive: do not exhaust effort on incremental variants.
  - The open problem is written down: composing an unseen conjunction from marginals.
  - The next attempt must be a real change of representation, for example an execution-decomposed program
    synthesiser (ExeDec-style subgoals in behaviour space) or a learned model of how operators combine relations.
    The latter is exactly what the cross-media line found to be relation-specific.
  - It will be taken up with that design, not as another variant.
