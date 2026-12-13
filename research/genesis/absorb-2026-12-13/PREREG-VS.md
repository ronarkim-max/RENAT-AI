# VS-1 pre-registration: Verbalized Sampling vs T3v3b mode collapse (12-13 12:35, before measurement)

- **External result:** Zhang et al., Verbalized Sampling (ICML 2026, PMLR 306). Asking for a distribution of k candidates with probabilities in one call raises creative-writing diversity 1.6–2.1×. The authors attribute mode collapse to typicality bias in preference data.
- **Our problem:** after T3v3b SFT, distinct passing laws fell 11 → 6 (mode collapse).
- **Conditions (same server: 4B Q4_K_M + lora-t3v3b, same temperature 0.8, same training-split prompts, seed 0):**
  - S1 (ENS 4071): 400 calls × 1 law, grammar v3.
  - VS5 (4071v): 80 calls × 5 laws = up to 400 laws.
  - The GBNF grammar is not applied (it allows only one law); grammar compliance is checked afterwards.
- **Measures:**
  1. Grammatical law count and distinct grammatical laws (canonical JSON).
  2. Behaviour-descriptor diversity of grammatical laws: number of occupied cells, mean pairwise distance.
  3. Seed both into the cloud law-invent at the same budget: pass rate and distinct passing laws (the PREREG-ENS procedure).
  4. Token / time cost (from job duration).
- **Verdict:**
  - Adopt VS: distinct grammatical laws ≥ 1.5× S1, and law-invent distinct passing ≥ S1.
  - Partial: diversity up but grammaticality falls so far that seeded results are ≤ S1. Then the next step is VS with grammar (k grammars) or VS on the base without the adapter.
  - Reject: diversity < 1.2×.
- **Integrity:** no locked evaluation or evaluation-split material is used; prompts are training-split only.
