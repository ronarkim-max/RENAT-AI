# ENS pre-registration: multi-model ensemble seeds for law invention (12-13 11:45, before measurement)

**Basis:**
- T3v3b gained alignment but distinct passing laws fell 11 → 6 (mode collapse).
- ShinkaEvolve's bandit-based LLM ensemble and novelty rejection, together with CodeEvolve and LLM-SR, show diversity coming from multiple proposers combined with search.

**Conditions** (law-invent run in the cloud, Stitch on, same budget and seeds 0–2):
1. **T3v3 seeds only** (existing proposals-t3v3).
2. **T3v3b seeds only**.
3. **9B seeds only** (grammar-constrained sampling).
4. **Ensemble seeds:** the union of 1–3, deduplicated by grammatical answer.

**Measurement:**
- On the same 60 law-eval v3 targets: pass rate, category match, distinct passing laws, novelty.
- Within the existing law-invent / law_task scoring rules, unchanged.

**Verdict:**
- **Ensemble adopted** if condition 4's distinct passing count is ≥ 1.3× the best single condition and its category match is ≥ the best single condition's.
- If only the 9B adds diversity, record it as "teacher diversity source", input to the DIST-T and logit-KD design.
- Otherwise record that the ensemble had no effect, and move on to a direct novelty-rejection implementation.
