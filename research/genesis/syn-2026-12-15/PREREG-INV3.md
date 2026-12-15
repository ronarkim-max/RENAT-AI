# INV-3 prereg: invent new expression rules from solved problems, and check that they help (12-16 09:40, before any library is learned)
## Absorbed framework
DreamCoder / LILO / Stitch-style wake–sleep library learning:
- **wake** — solve tasks;
- **sleep: abstraction** — compress the solutions into reusable abstractions;
- **sleep: dreaming** — train the recognition model on the library's samples. Dreaming is not in this step.

Stitch could not be installed here (package install blocked), so a small abstraction learner is written in-repo (`scripts/syn/library.py`): number holes, recurring patterns across different solutions, utility = (uses − 1) × (operators − 1), non-nested.

## Procedure
1. **Wake corpus:** the best program per arm and target from the SYN-1b evaluation (test2, seed 778). No test3 data is used.
2. **Abstraction:** at most 12 macros; each keeps its hole distributions.
3. **Prior:** each random sub-program request becomes a macro instance with probability 0.3.

## Test (new targets: test3, seed 779, first 100 valid; MSS, Wilcoxon two-sided, paired)
- **evo64-lib vs evo64:** the same render-in-the-loop evolution and the same seeds; only the program prior differs.
  - **Verdict: the library helps search** if evo64-lib < evo64, p < 0.05.
- **Invention measures (reported, no verdict):** 1,000 random programs from each prior:
  - fraction that render to non-silent, finite audio;
  - mean pairwise distance in the m2 audio-embedding space (diversity);
  - median distance to the nearest training program (novelty relative to memory).
- A library that only reproduces the corpus would raise validity and lower novelty. That trade-off is reported, not hidden.
