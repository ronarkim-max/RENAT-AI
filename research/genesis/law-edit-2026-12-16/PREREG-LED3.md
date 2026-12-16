# LED-3: a learned forward model of laws (structure → behaviour) used to imagine edits before running them (pre-registered 12-16 17:05 KST)

## Motivation (LED-2)
- The policy learned which operator removes which failure, and acceptance rose, but full success did not.
- What is missing is predicting **which behaviour** (6 categories) a candidate law will have. Without that, every arm
  hits the target categories by chance.
- SYN-1b's audio analogue failed: the program predictor ranked mutants too coarsely (ρ 0.46). Laws are a different
  domain: the behaviour is 6 categorical descriptors of a small dynamical system, and the surrogate can be trained on
  hundreds of thousands of exact simulations.

## Surrogate S (no simulation at use time)
- **Input:** a symbolic description of the law:
  - hashed structural n-grams per slot (operator, parent operator, depth);
  - the dependency graph (which f_i reads u or var_j; which state variables and u the output reads; whether u reaches
    the output);
  - gains A and c, scale and n.
- **Output:** P(accepted) and a 3-way distribution for each of the 6 categories.
- **Training data:** random laws and their LED-2 operator edits, simulated with the Rust simulator. Skeleton-hash
  split as before.

## Repair arm SUR (same budget: tries = 20 simulations per step, at most 3 steps)
- Per step, 200 candidate edits are drawn from LED-2's operator policy. S scores them, and **only the 20 best are
  simulated**. The score is the expected (accepted × category match to the target).
- **Arms on the same 313 T3 failures × 2 seeds:**
  - RAND;
  - LED2: 20 candidates from the same policy, no surrogate. This isolates the surrogate;
  - SUR;
  - SUR-shuf: S scores against another episode's target. Controls for "the target is used".
- **Primary:** full success. SUR > LED2 and SUR > RAND, each p < 0.01 (paired sign test); SUR > SUR-shuf, p < 0.01.
  Diversity guard as before.
- **Reported:**
  - Surrogate accuracy on held-out skeletons (acceptance AUC; per-category accuracy against the majority class).
  - Accuracy on the real T3 laws, which are out of distribution for S.
  - CPU time of the surrogate per candidate.

## Prior art checked (before results)
- **Surrogate-assisted GP** using phenotypic characterisation: Hildebrandt & Branke 2014; Zaefferer et al. (kernels
  for GP surrogates).
- **Learned semantics-aware search operators:** Wyrwiński & Krawiec, arXiv 2502.04568. A GNN over the program and
  data graph produces a saliency over nodes, i.e. where to edit, and beat tree GP on symbolic regression.
- **LED-3's difference:** the targets are categorical behaviour of dynamical systems from an oracle, and the test
  starts from real language-model failures. If LED-3 fails, the next candidate is that line's GNN node-saliency
  operator over the law graph, not a new invention.
- **Amendment before any data existed (17:10):** surrogate data is 12,000 base laws × 9 = 108 k rows instead of
  30,000. Generation ran at about 500 laws/min. Nothing else changed.
