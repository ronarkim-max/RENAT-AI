# INV-11 results (12-17 01:46 KST): library learning with sleep-phase retraining. Rejected

Prereg: `PREREG-INV11.md` (00:12). Script: `scripts/laws/inv11.py`. Summary: `data/inv11-summary.json`.
- **Library and data:**
  - 899 curated compositions as parts (1,960 parts in total).
  - 300 k sims → 136,411 rows over 376 combinations (42 more combinations reached than the base data's 334).
  - Replay audit 0/1000.
- **Training:** three networks of 550,546 parameters; about 29 min each on the loaded sandbox.

| set | INV4-base | INV4-lib (retrained) | lib vs base |
|---|---|---|---|
| unseen 8 (120 pairs) | 32 | 25 | 14:21, p = 0.31 |
| strict 30 (270 pairs) | 122 | 125 | 44:41, p = 0.83 |

- **Rejected.** Retraining over the grown library reaches 42 more *training* combinations, but it does not reach the
  held-out ones better.
- **Reading across INV-5 to INV-11 (seven designs):**
  - Every network-side change that helped (INV-6/8 rerankers) helped only near the training distribution.
  - Nothing has moved the unseen-8 set beyond noise (about 25–36 of 120 for every arm).
  - The unseen-8 combinations may need parts or dynamics that a 2-part composition, even over a grown library, rarely
    produces. In a 100 k random exploration each was found only 2–20 times.
  - So the limit may be the **search space's reachability**, not the network. That is an empirical question:
    - **Next:** measure the realisability ceiling, i.e. how often each unseen-8 combination appears among 1 M random
      compositions over the base vs the grown library. If the grown library does not raise reachability, library
      learning cannot help, and the problem is the composition grammar (more states, more operators), not the
      learner.

## Reachability diagnostic (02:27; `data/reach.json`, 200 k random compositions per arm)
| arm | unseen-8 hits per 10 k valid | per-combination hits (sorted) |
|---|---|---|
| base library | 15.8 | 2, 3, 4, 6, 16, 18, 23, 91 |
| grown library | 23.0 | 5, 6, 10, 12, 27, 41, 58, 114 |
| grown, first part from the library | 30.4 | 8, 14, 15, 20, 40, 54, 78, 159 |

- The grown library makes unseen combinations **1.5–1.9× more reachable**, and lifts the rarest combination from 2 to
  8 hits.
- INV-11's retrained proposer did not exploit this (25 vs 32). Reachability is not the binding limit: the learner's
  mapping from an unseen *wish* to the rare compositions that realise it is.
  - INV4-base at about 27% per wish is already about 7× random search on the grown library.
- **The law line needs a different representation of the wish → composition map**, not more parts or more search.
  The cross-media results (relation-level, rank-based experts, with pass-through vs combination rules) suggest
  factorising by relation:
  - one relation expert per key, combined by search, trained on all keys' marginal data (which *is* available for
    unseen conjunctions);
  - this is the INV-8 per-key model, but used *generatively*, as a product of experts that propose, not only as a
    filter.
  - Recorded as the next law design.
