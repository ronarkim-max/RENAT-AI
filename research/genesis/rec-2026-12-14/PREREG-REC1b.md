# REC-1b prereg: does the network learn context beyond the prior as experience grows? (12-14 21:25)
REC-1 left the R network tied with the B2 frequency prior (25 vs 24). Hypothesis: the gap between the ceiling (78) and top-4 (46–49) is made of context-dependent items (the same parameter acts differently depending on topology and current values). B2 cannot learn context by construction, so a network should overtake it as the data grows.

## Setup
- Data: existing 600 works (9000–9599) + **3,000 new works (10000–12999)**, same generator (`rec_data.py`, 24 single-parameter edits per work).
  - Training sets 500 / 1,500 / 3,500 works; validation is always 9500–9599.
- Models: R, F, B2 (same code as REC-1), plus **R+P** (the B2 prior logit as an input feature to R; neural residual over the symbolic prior).
- Evaluation: holdout 8000–8029, top-1 and top-4, rendered and judged.
- Training is sequential (no concurrent torch processes; F-037 lesson), with time measured.

## Verdict
- **Context learning confirmed:** on the largest data, (R or R+P) > B2 with McNemar p < 0.05 on the holdout, **and** the network's gain grows with data volume (B2 saturates).
- Otherwise rejected: with single-edit tasks, the prior is enough; move on to REC-2's context-dependent tasks.
