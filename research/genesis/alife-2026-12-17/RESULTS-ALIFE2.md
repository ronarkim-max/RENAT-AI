# ALIFE-2 results (12-17): primary MET. The goal-directed proposal beats MAP-Elites by 1.21× (5/5 seeds); about 40 % of the gain comes from goal-directed parent and mutation choice and about 60 % from the learned model (post-hoc ablation)

- **Prereg:** `PREREG-ALIFE2.md`, commit d051b93, pushed before the counted run. Code frozen at that commit.
  - A post-hoc ablation arm was added afterwards; G/GP behaviour was unchanged. Re-running G on seed 99 at budget
    400 gave 62, identical to the smoke test.
- **Run:**
  - `nice -n 19 python3 scripts/alife/alife2.py alife2.json 1500 10 11 12 13 14`, giving 20 runs.
  - The first invocation was stopped by my own 10-minute shell timeout after 14 runs. The script resumed and
    skipped completed runs; runs are deterministic per (arm, seed), so nothing was re-drawn.
  - Peak RSS was 383 MB. Total about 12.5 min wall time for the counted runs, plus about 2.5 min for the ablation.
    E1 was untouched.
- **Data:**
  - `alife2.json` holds counts, curves, mechanism rates and full traces.
  - `alife2_ablation.json` holds the GN arm.
  - Floats were rounded to 5 decimals after counting.

## Distinct viable behaviour cells at 1500 sims (625-cell map), new seeds 10–14

| seed | R | ME | **G** (online model) | GP (+ALIFE-1 prior) | GN (ablation, no model) |
|---|---|---|---|---|---|
| 10 | 75 | 121 | **165** | 149 | 131 |
| 11 | 73 | 111 | **134** | 125 | 127 |
| 12 | 87 | 123 | **139** | 135 | 127 |
| 13 | 75 | 116 | 130 | 129 | **133** |
| 14 | 87 | 119 | **147** | 140 | 121 |
| mean | 79.4 | 118.0 | **143.0** | 135.6 | 127.8 |

## Criteria

| criterion | result | verdict |
|---|---|---|
| **P:** G > ME on ≥ 4/5 and mean ratio ≥ 1.10 | 5/5, ratio **1.211** | **MET** |
| **S1:** GP > ME, same criterion | 5/5, ratio 1.149 | met |
| **S2:** G vs R and GP vs R, 5/5 and ratio ≥ 1.25 | G 5/5, 1.81; GP 5/5, 1.72 | met |
| **S3 (3 bins):** G/ME and GP/ME | G 5/5, 1.087; GP 5/5, 1.172 | sign holds; gain smaller on the coarse grid |
| **S3 (8 bins):** G/ME and GP/ME | G 5/5, 1.211; GP 4/5, 1.073 | sign holds, so the gain is not only fitting the 5-bin grid |

### S4 (exploratory)

| measure (mean of 5 seeds) | R | ME | G | GP | GN |
|---|---|---|---|---|---|
| creature-like cells (ncomp ≤ 4, occ < 0.2) | 13.0 | 21.6 | 28.4 (5/5 > ME, 1.33×) | 26.6 | 28.8 |
| viable fraction | 0.30 | 0.67 | 0.74 | 0.78 | 0.64 |
| new-cell rate per proposal after warm-up | 0.036 | 0.066 | **0.088** | 0.079 | 0.077 |
| goal-hit rate (lands exactly in the sampled goal) | – | – | 0.0005 | 0.002 | – |
| cells at 500 / 1000 sims | 49 / 65 | 66 / 104 | 79 / 121 | 83 / 116 | 67 / 110 |

## Interpretation (honest)
- **The learned proposal now steers towards novelty:**
  - The new-cell rate per proposal is 0.088 vs 0.066 for ME, about 1.33×.
  - It does so mostly by *expected-new-cell* direction, not by reaching the exact goal. The goal-hit rate is about
    0.1 %, consistent with the offline pilot: exact-cell accuracy is only about 15 %, because the genome→cell map
    is noisy.
  - Mechanistically, IMGEP goal sampling acts here as a frontier-directed choice of parents, and the ensemble acts
    as a soft novelty and viability filter.
- **Post-hoc ablation GN (not preregistered, exploratory):** same goals, parents and mutation scales, but the
  candidate is chosen at random.
  - GN alone beats ME: 5/5, 1.085×.
  - G beats GN: 4/5, 1.12× on cells; 5/5, 1.07× on 8 bins; but only 1.02× on 3 bins and 1.00× on creature-like
    cells.
  - So of the G − ME gain of 25 cells, about 10 comes from goal-directed parent selection and mutation scales, and
    about 15 from the model.
  - The model's extra cells are *not* additional creature-like cells.
- **Prior data did not help (GP < G, 5/5 on 5 bins):**
  - The ALIFE-1-trained ensemble is more conservative. It has a higher viable fraction (0.78) but finds fewer new
    cells, which repeats ALIFE-1's exploit tendency.
  - On 3 bins GP > G (1.07×). The transfer helps coarse coverage only.
  - An online model is enough and preferable for this method.
- **Limits:**
  - Four hand-made descriptors; viability is persistence over 200 steps; no FM or visual judgement; nothing was
    viewed.
  - The budget is equal in simulations. G costs about 15–25 % more wall time per run because of model fits;
    GP costs about 2.5× more.
- **Next:**
  - The same G proposal on FM-embedding cells (ASAL+CLIP; needs approval).
  - Replace the hand bins with a learned descriptor space (AURORA-style) once a second medium shares the trace
    library.

## Common trace format: `alife_traces_v1.npz` (made by `scripts/alife/export_traces.py`)
1. One `np.savez_compressed` file, no pickle, tagged `format = "renat-alife-trace-v1"`. It holds 60,000 rows:
   ALIFE-1 (22,500), ALIFE-2 (30,000) and the ablation (7,500), one row per simulation.
2. **`genome`** is float32 (M,6) in [0,1]⁶; the mapping to Lenia parameters is in the `lenia.py` docstring.
   Genomes are deterministic programs.
3. **`desc`** is float32 (M,5): occ, speed, cv, ncomp, mass at t = 200 (`desc_names`).
4. **`cell`** is int8 (M,4): the 5-bin index per descriptor (`lenia.EDGES`), or −1 if not viable.
5. **`seed`** is int16; **`arm`** is int8 into `arm_names` (R, ME, L, G, GP, GN); **`study`** is int8 into
   `study_names`; **`order`** is int16, the simulation index within its run. Discovery order is therefore
   recoverable.

The repo `.gitignore` excludes `*.npz`, so the file (1.8 MB) is not committed. Regenerate it bit-for-bit from the
committed JSON with:

```
python3 scripts/alife/export_traces.py research/genesis/alife-2026-12-17/alife_traces_v1.npz \
  research/genesis/alife-2026-12-17/alife1.json research/genesis/alife-2026-12-17/alife2.json \
  research/genesis/alife-2026-12-17/alife2_ablation.json
```
