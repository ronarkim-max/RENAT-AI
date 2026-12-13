# ENS results (12-13 16:15): ensemble seeds have no effect — the search system already saturates the 60 targets

Procedure:
- `scripts/ens_eval.py`, Stitch v3 system search, budget 15,000 (proposal evaluations included), seeds 0–2.
- Same 60 law-eval v3 targets; per target, the run's best accepted law.
- One run takes about 15 s of CPU.

| Seed condition | Seeds (grammatical) | Pass | Category match | Distinct passing laws | Cells |
|---|---|---|---|---|---|
| None (search only) | 0 | 0.961 | 0.994 | 48.3 | 34.3 |
| T3v3 | 302 | **0.972** | 0.994 | **49.0** | 35.0 |
| T3v3b | 364 | 0.933 | 0.989 | 47.7 | 36.0 |
| 9B (GBNF) | 370 | 0.950 | 0.992 | 45.7 | 35.7 |
| Union | 1,036 | 0.900 | 0.983 | 46.0 | 36.0 |

Proposal-level diversity (before search; `scripts/proposal_diversity.py`):

| Proposals | Grammatical | Oracle-accepted (distinct) | Descriptor cells |
|---|---|---|---|
| T3v3b | 364 | 69 | 66 |
| 9B | 370 | 17 | 17 |
| T3v3b ∪ 9B | 734 | 86 | 80 |

- **Pre-registered verdict: ensemble rejected** (distinct passing 46.0 is below the best single condition's 49.0).
  - The 9B is not a "teacher diversity source" either: its grammar compliance is high but oracle acceptance is only 4.6%.
- **More important finding:**
  - The search-only baseline reaches pass 0.96 and 48 distinct passing laws.
  - The single-shot model law-eval scores (OFF 0.60 / T3v3b 0.85, distinct 11 / 6) are **not a bottleneck for system capability** at this budget.
  - The cost is about 15 s of CPU.
- **Decision (opportunity cost):**
  - Stop further investment in law-SFT and diversity improvement against these targets.
  - Law invention must be re-measured on a harder target set (higher dimension, longer horizon, multiple coupled media).
  - Until that set exists, the model's contribution is limited to search priors.
  - Preserve the T3v3b alignment gain as is.
