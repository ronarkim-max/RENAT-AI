# INV-4 results (12-16 19:13 KST): RENAT's own network internalises inverse design. All three pre-registered criteria pass

- **Data:** 300,000 simulated random compositions plus the Table handoff's accepted train-split compositions.
  - 119,799 hindsight-relabelled rows over 334 behaviour combinations.
  - 36,838 rows dropped because their measured combination was a benchmark, eval or locked one: 70 excluded
    combinations plus the hash-held-out quarter.
  - **Replay audit: 0 mismatches in 1,000.** Generation took 1,166 s on 2 sandbox cores.
- **Network:** 435,474 parameters, autoregressive wish → (part, side) → (part, side) → (output rule, time scale), parts
  embedded from their measured descriptors. Trained in **52 s** on CPU.
- **Benchmark:** the Table session's strict 30 targets (unseen behaviour combinations; none appears in INV-4's
  training targets), budget 100 simulations, all arms re-run on this machine:

| Arm | exact (6/6) | mean match | mean simulations | mean seconds per wish |
|---|---|---|---|---|
| mutation (100) | 5 | 0.833 | 92 | 0.22 |
| learned_compose (Table session; 6,000 warm-up sims, refit per wish) | 16 | 0.911 | 66 | 13.42 |
| **INV4 (one forward pass + ≤ 100 sims)** | **14** | 0.906 | 71 | **0.43** (proposal 0.13) |
| INV4-shuf (another wish) | 1 | 0.767 | 98 | 0.55 |
| mutation-4000 | 19 | 0.939 | 2,229 | 5.46 |

- **P1, the wish is used:** INV4 vs INV4-shuf 13 vs 0, p = 0.0002. **Pass.**
- **P2:** INV4 vs mutation-100 10 vs 1, p = 0.012. **Pass.**
- **P3 (amortisation):** INV4 exact 14 ≥ 0.8 × 16 = 12.8, and its time per wish is 0.43 s against 13.4 s (31× less,
  well under the 1/10 limit). **Pass.** INV4 vs learned_compose head to head: 1 vs 3 (p = 0.63, no detectable
  difference).
- **Honest accounting:**
  - **One-time costs:** 300 k data simulations (1,166 s) and 52 s of training. learned_compose's one-time warm-up is
    6,000 simulations (56 s here) plus a refit per wish.
  - **Per second:** with 13× more time per wish, plain mutation (4,000 simulations) solves 19, more than either
    learned method. The network's advantage holds in the low-budget, fast-answer regime that co-creation needs
    (a deep answer under 1 s). It is not a better method at unlimited budget.
  - Distinct parts proposed per wish: about 98, so there was no collapse onto a few parts.
- **What this shows:** the composition capability previously held by a search loop (forward-model ranking plus
  per-wish refits) is now held by RENAT's own weights.
  - It generalises to behaviour combinations it never saw as targets.
  - It is learned purely from verified, replay-audited experience. This is the first experience-internalisation
    result in this line to pass its criteria (SELF-1 was contaminated, and traj S1/S2 collapsed).
- **Next:**
  1. INV-5: CrossBeam-style conditioning on the executed results of earlier proposals within a wish, to close the
     gap to mutation-4000 at low cost.
  2. LAT-1: this network as the receiver of a language model's latent.
  3. The same internalisation for a second medium.
