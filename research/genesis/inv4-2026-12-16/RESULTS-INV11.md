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
