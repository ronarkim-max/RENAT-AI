# XMED-1 results (12-17): primary NOT MET. The ALIFE-2 goal-directed search does not transfer to law composition (G/ME 1.051, 4/5); it stays medium-specific

- **Prereg:** `PREREG-XMED1.md`, commit dff18b0, pushed before the counted run. Code frozen at that commit
  (`scripts/xmedia/xmed1.py`). The selftest confirms the ported `Ensemble`/`frontier` reproduce `alife2` exactly.
- **Run:** `nice -n 19 python3 scripts/xmedia/xmed1.py run xmed1.json 3000 10 11 12 13 14`, 25 runs, one pass.
  - Wall time about 8 min. Main-process CPU 245 s, plus the Rust law-sim child (small). Peak RSS 142 MB.
  - E1 was untouched. No E1 sealed sets were used or printed.
- **Data:** `xmed1.json` holds per-run counts, curves, stage counts, mechanism rates and cell lists.
  - Full traces (11 MB) were not committed. Runs are deterministic per (arm, seed); the command above regenerates
    them.

## Distinct category combinations at 3000 sims (729 possible)

| seed | R | ME (1 field) | ME2 (2 fields) | **G** (ported ALIFE-2) | GN (no model) | G/ME |
|---|---|---|---|---|---|---|
| 10 | 182 | 172 | 191 | 198 | **208** | 1.151 |
| 11 | 173 | 179 | **191** | 178 | 189 | 0.994 |
| 12 | 194 | 188 | **210** | 192 | 201 | 1.021 |
| 13 | 178 | 174 | **211** | 183 | 202 | 1.052 |
| 14 | 186 | 186 | **199** | 193 | 190 | 1.038 |
| mean | 182.6 | 179.8 | **200.4** | 188.8 | 198.0 | **1.051** |

## Criteria

| criterion | result | verdict |
|---|---|---|
| **P:** G > ME on ≥ 4/5 and mean ratio ≥ 1.10 | 4/5, ratio **1.051** | **NOT MET** (ratio) |
| S1: combos not in memory (114 memory combos), G vs ME / G vs R | 5/5, 1.061 / 4/5, 1.037 | not met (< 1.10) |
| S2: G vs R, distinct combos | 4/5, 1.034 | not met |
| S3: G vs ME2; G vs max(ME, ME2) | 1/5, 0.944; 1/5, 0.944 | G loses to the 2-field ME |
| S4: fine grid (6 sub-bins per key), G/ME | 5/5, 1.134 (but G 836 < R 847 < ME2 934) | G only beats the weakest arm |

### S5 (no threshold, mean of 5 seeds)

| measure | R | ME | ME2 | G | GN |
|---|---|---|---|---|---|
| viable fraction | 0.511 | 0.759 | 0.651 | **0.806** | 0.669 |
| unique genomes / 3000 | 3000 | 1871 | 2713 | 2020 | 2549 |
| post-warm-up new-combo rate | 0.042 | 0.040 | 0.047 | 0.043 | 0.046 |
| goal-hit rate | – | – | – | 0.0003 | 0.0004 |
| combos at 1000 sims (curve) | 125.2 | 127.0 | 135.2 | 134.4 | 131.2 |
| union over 5 seeds | 267 | 279 | 301 | 286 | 301 |

- **Ablation reading:**
  - GN vs ME is 5/5 at 1.103, and G vs GN is 1/5 at 0.954. Goal-directed parents with mixed mutation scales help
    a little. The learned ensemble **hurts** in this medium (in ALIFE-2 it supplied about 60 % of the gain).
  - GN does not beat ME2 (198.0 vs 200.4). The GN gain is explained by the larger mutation steps, not by goal
    direction.

## Why it did not transfer (observations, not tested causes)
1. **The model steers toward viability, not novelty.**
   - G has the highest viable fraction (0.81) but re-simulates the most duplicate genomes: 2,020 unique out of
     3,000.
   - The expected-new-cell term almost never fires: goal hits are 0.03 %, and the new-combo rate is no better
     than R's.
   - The 29-d genome→category map, through a random part index, is far less predictable from a single run's data
     than Lenia's smooth 6-d genome.
2. **The grid is coarse and partly locality-free.**
   - Resampling one field jumps to an unrelated part.
   - The plain mutation-size change (ME → ME2, +11.5 %, 5/5) matters more than any steering.
   - Random search is already close to ME: R 182.6 vs ME 179.8.
3. **The early advantage fades.** G is ahead at 1,000 sims (134 vs ME 127) and loses that lead by 3,000.

## Verdict
By the preregistered rule, **NOT MET**: the ALIFE-2 goal-directed + online-ensemble search is **not** a candidate
for the shared cross-media library. It stays medium-specific (Lenia). This run makes no claim on the narrower
"larger/mixed mutation steps" effect. It was not the preregistered hypothesis and would need its own prereg.

F-entry: **F-XMED1 (12-17):** ALIFE-2 IMGEP+ensemble search ported faithfully to depth-1 law composition gave G/ME 1.051 (4/5) < 1.10, lost to ME2 (0.944) and to its own no-model ablation (0.954); model raised viability (0.81) but duplicated genomes (2020/3000 unique) — abstraction stays Lenia-specific.
