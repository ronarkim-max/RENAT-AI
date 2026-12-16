# INV-6: RENAT's proposer (INV-4) + the execution-aware forward model (linearisation) as verifier (pre-registered 12-16 19:28 KST)

- **Components, both already in the repository:**
  - INV-4: own network; wish → compositions.
  - The Table session's `compose.Forward`: boosted trees over parents' descriptors and **linearisation** (rest state,
    Jacobian eigenvalues, output sensitivities), with 6,000 warm-up simulations as in the benchmark.
- **INV6:** INV-4 proposes its top 500 unique compositions. The forward model scores them (P(valid) × P(categories)),
  and they are simulated in that order, at most 100. No refit within a wish, so wishes stay independent.
- **Arms on the strict 30 (budget 100):** INV4, INV6, and learned_compose (re-run, same warm-up).
- **Criteria:**
  - INV6 ≥ learned_compose exact, and INV6 > INV4 (sign test, p < 0.05, or at least +4 exact with no wish lost).
  - Time per wish reported, including the forward model's feature cost (about 1.5 ms per candidate × 500).
