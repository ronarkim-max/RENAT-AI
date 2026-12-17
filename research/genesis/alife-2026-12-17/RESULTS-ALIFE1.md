# ALIFE-1 results (12-17 16:29 KST): P1 met, but the gain belongs to MAP-Elites, not to the learned proposal

- **Prereg:** `PREREG-ALIFE1.md`, commit 73d3b6f, pushed before the run.
- **Run:** `nice -n 19 python3 scripts/alife/alife1.py alife1.json 1500 0 1 2 3 4`. 15 runs of 22–34 s each, about
  6 minutes of CPU in total. E1 was left untouched.
- **Data:** `alife1.json` holds per-run counts, discovery curves, and the full traces (genomes, viable flag,
  descriptors). Floats were rounded to 4–5 decimals after the run to save space; the counts were taken before
  rounding.

## Distinct viable behaviour cells at 1500 simulations (625-cell map)

| seed | R | ME | L |
|---|---|---|---|
| 0 | 92 | 123 | 123 |
| 1 | 82 | 122 | 113 |
| 2 | 90 | 131 | 144 |
| 3 | 78 | 132 | 112 |
| 4 | 79 | 124 | 124 |
| mean | 84.2 | 126.4 | 123.2 |

## Criteria

| criterion | result | verdict |
|---|---|---|
| **P1:** L > R on all 5 seeds and mean ratio ≥ 1.25 | 5/5, mean ratio **1.46** | **PASS** |
| **S1:** ME > R, same criterion | 5/5, mean ratio **1.51** | PASS (replicates the literature) |
| **S2:** L > ME on ≥ 4/5 and ratio ≥ 1.05 | L wins 1, ties 2, loses 2; ratio **0.975** | **FAIL**: the learned proposal adds nothing over MAP-Elites |
| **S3 (3 bins):** L/R and L/ME | L/R 5/5, ratio 1.29. L/ME 2/5, ratio 1.01 | the P1 sign holds; L ≈ ME |
| **S3 (8 bins):** L/R and L/ME | L/R 5/5, ratio 1.94. L/ME 3/5, ratio 1.03 | the P1 sign holds; L ≈ ME |

S4 (exploratory):

| measure | R | ME | L |
|---|---|---|---|
| viable fraction | 0.31 | 0.66 | **0.78** (L > ME on 5/5) |
| localized ("creature-like") cells | 11.6 | **25.8** | 23.4 |

Discovery curves (mean distinct cells):

| simulations | R | ME | L |
|---|---|---|---|
| 300 | 39 | 40 | 35 |
| 500 | 53 | 71 | 62 |
| 1000 | 72 | 106 | 103 |
| 1500 | 84 | 126 | 123 |

## Interpretation
- **The executor and search behave as the literature predicts.** Illumination search fills about 1.5× more
  behaviour cells than random, and about 2× more creature-like ones, at an equal simulation budget.
  - ALife now exists in RENAT as a runnable medium with its own descriptors and saved traces.
- **P1 passes only because L contains MAP-Elites.** The learned part did not help diversity: S2 fails.
  - The kNN surrogate made L **exploit**: viable fraction 0.78 vs 0.66, but no more new cells.
  - Likely cause (diagnosis, not tested): the surrogate's "predicted new cell" term is almost always 0. Nearest
    neighbours of a mutated parent fall in already-filled cells, so the score reduces to P(viable).
  - A surrogate trained on a 6-d genome with k=5 cannot predict *which* new cell a mutation reaches. Novelty needs a
    descriptor-space model (AURORA-style learned descriptors, or an FM embedding as in ASAL), not a viability
    filter.
- **No claim of artistic or visual novelty.** Cells are four hand-made statistics. Nothing was viewed or rated.

## Next (decision points)
1. **Without approval:** replace the viability filter with a novelty-directed proposal, e.g. a per-genome
   forward model genome→descriptor with ensemble disagreement as the novelty bonus. This is a new prereg (ALIFE-2),
   with the same budget and seeds.
2. **Needs approval:** ASAL code (Apache-2.0) plus a pinned CLIP checkpoint on the PC runner, through an allowlist
   entry. That would let FM embeddings define cells and calibrate RENAT's descriptors against them (AM-2 §C.2/5).
3. **Fusion (AM-2 §C.3):** the 22,500 ALife traces in `alife1.json` are the first non-music, non-visual traces
   available to the shared abstraction library. The ≥ 2-media rule applies when that library is built.
