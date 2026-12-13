# VS-1 results (12-13 14:55): Verbalized Sampling — rejected (4B + T3v3b)

Same server (4B Q4_K_M + lora-t3v3b), temperature 0.8, training-split prompts, seed 0. Measured with `scripts/proposal_diversity.py`.

| Condition | Rows | Grammatical | Distinct | Oracle-accepted (distinct) | Descriptor cells | Mean pairwise distance |
|---|---|---|---|---|---|---|
| S1 (400 calls × 1, GBNF v3) | 400 | 364 | 364 | **69** | **66** | 1.715 |
| VS5 (80 calls × 5, no GBNF) | 398 | 310* | 310 | 38 | 36 | 1.660 |

\* The model added a `"p"` field to every object, so the strict key check rejected all of them as-is (0/398).
- Grammar was measured after stripping only `p` (verbal probabilities were mostly 1.0, i.e. uncalibrated).
- Recorded as failure F-031.

- **Verdict:**
  - Distinct grammatical laws 0.85× (< 1.2×): **rejected** per the pre-registration.
  - Accepted laws and cells are also about half (0.55×). The seeded law-invent comparison was skipped because the verdict is already settled.
- Interpretation:
  - The paper reports that larger models benefit more from VS. A 4B model with a single-law format SFT adapter does not gain diversity from VS.
  - It loses the per-call grammar constraint and spends its five laws in a narrow region.
  - VS's premise is "release diversity kept in the base distribution"; T3v3b collapses at the adapter level.
- Next: ENS (9B seeds, 4073 in progress) and weight/activation steering (CreativityNeuro / STARS, adapter_tools approval needed).
