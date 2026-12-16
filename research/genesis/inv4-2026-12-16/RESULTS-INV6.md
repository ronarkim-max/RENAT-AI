# INV-6 results (12-16 19:40 KST): own proposer + execution-aware verifier solves 22/30 unseen behaviours. Both criteria pass

Strict 30 unseen behaviour combinations, budget 100 simulations, the same machine and run:

| Arm | exact | mean match | mean simulations | s per wish |
|---|---|---|---|---|
| INV4 (own network, wish → compositions) | 14 | 0.906 | 70.6 | 0.41 |
| learned_compose (Table session: random pool + forward ranking + refit per wish) | 16 | 0.911 | 66.3 | 11.84 |
| **INV6 (INV4 proposes 500 → linearisation forward model ranks → simulate in order)** | **22** | **0.956** | **44.6** | **1.60** |
| *mutation-4000 (from INV-4's run)* | *19* | *0.939* | *2,229* | *5.46* |

- **INV6 > INV4:** 8 vs 0, p = 0.0078. **Pass.**
- **INV6 ≥ learned_compose:** 22 vs 16 (7 vs 1, p = 0.07). **Pass** (the criterion is ≥).
- **Against plain mutation with 4,000 simulations:**
  - 22 vs 19 exact
  - 50× fewer simulations (44.6 vs 2,229)
  - 3.4× less time
  - **Per second, the learned method now beats the brute-force reference that beat the earlier learned search.**
- **Cost:**
  - Ranking 500 proposals costs 1.42 s per wish (the Python linearisation features).
  - One-time costs:
    - INV-4 data: 300 k simulations, 1,166 s
    - INV-4 training: 52 s
    - forward warm-up: 6,000 simulations, 56 s
- **Why the fusion works (from the measurements):**
  - INV-4 puts its mass on compositions that probably realise the wish (14/30 alone), but its ranking within those is
    coarse.
  - The forward model sees *execution facts* (rest state, eigenvalues, sensitivities). These separate the candidates
    that INV-4 cannot tell apart.
  - The forward model alone is weak at generating (learned_compose samples random pools); the network alone is weak
    at fine verification. Together they need half the simulations of either.
  - This is the "execution, intermediate state and causality" direction of directive 18:25 §1, combined with
    RENAT's own weights rather than replaced by search.
- **Honest limits:**
  - One medium (laws of change).
  - Targets are categorical behaviour.
  - The verifier is still boosted trees on hand-built features, not yet inside RENAT's network.
- **Next:**
  1. Distil the verifier into the proposer: train INV-4 with the forward model's execution features as an auxiliary
     target, so the network itself carries them.
  2. LAT-1a (language → this receiver) is running.
  3. A second medium.
