# SYN-1 results: render-free search rejected; memory (retrieval) wins; render-in-the-loop seeded from the learned space beats plain evolution (12-15 16:30)
- m1: ~13.5 k programs (8 shards), 12 epochs CPU, ~1.4 M parameters. Validation program↔sound retrieval@1 within 256 = 0.59.
- Test: 100 targets, seed 777. Metric: MSS (lower is better); "match" = MSS < 1.5.

| Arm | renders | median MSS | mean | matches < 1.5 | < 3 |
|---|---|---|---|---|---|
| evo8 | 8 | 7.63 | 11.76 | 0 | 0 |
| **retr8** (8 nearest by learned audio embedding) | 8 | **6.12** | **6.09** | 1 | 6 |
| lat8 (render-free evolution in the learned space) | 8 | 7.70 | 38.68 | 0 | 2 |
| latA (adaptive stop at a match) | 8.0 (never stopped) | 7.68 | 10.91 | 0 | 2 |
| evo64 | 64 | 6.18 | 6.72 | 0 | 0 |
| lat8evo56 | 64 | **5.91** | 6.30 | 0 | 3 |

## Verdicts
- **Fusion helps at equal renders:** rejected. Part (a) lat8 < evo8 fails (51/100, p=0.75). Part (b) holds: lat8evo56 < evo64, 65/100, p=0.0005.
- **Render-free search beats retrieval:** **rejected, reversed.** retr8 is better than lat8 in 89/100, p=1e-13.
- **Efficiency leap via the learned space (lat8 ≤ evo64):** rejected (lat8 worse, p=3e-6). Not run: evo512 subset.
- Observed, not a prereg criterion: **retr8 (8 renders) beats evo64 (64 renders)**, 64/100, p=0.002. That is an **8× render-efficiency gain from learned memory**, not from search.
- **latA:** never reached a match, so it saves nothing here.
- Exact recovery (MSS < 1.5) essentially failed in every arm (≤ 1/100). Sound → program reconstruction is far from solved.

## Diagnosis
- Evolution inside the learned space exploits the predictor: lat8's mean of 38.7 includes broken or silent programs the predictor rated highly.
- The predictor ranks between-program differences (retrieval works) but not near-miss differences. It was trained with random negatives only.
- SYN-1b (prereg written after the interim) tests hard-negative training on mutation neighbourhoods and trust-region search around remembered programs, on a new test seed 778.

## What holds, honestly
- The one positive result is that **a small learned joint program–sound space used as memory finds better starting programs with 8 renders than blind evolution finds with 64.** Seeding render-in-the-loop evolution from it (lat8evo56) is the best 64-render method.
- The neural model's internal search alone is not yet trustworthy.
