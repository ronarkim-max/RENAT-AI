# WM-1 results (12-13 13:45): per-work tiny world model of the Table

Data:
- A/work, 480 random multi-parameter renders (all ok) plus the existing single-edit map (177).
- Raw data in data/world-A.jsonl.

## 1. Prediction: 5-fold held-out R² (world rows only are scored; map rows are train-only)

| Model | level | level range | brightness | events/s | L/R corr | level slope | brightness slope |
|---|---|---|---|---|---|---|---|
| ExtraTrees (world only) | 0.816 | 0.890 | 0.797 | 0.575 | 0.347 | 0.836 | 0.155 |
| Additive+map | **0.950** | 0.806 | **0.892** | 0.468 | 0.203 | 0.762 | −0.121 |
| **Map-additive zero-shot (no world rows trained)** | 0.892 | **0.873** | 0.733 | 0.302 | 0.220 | **0.849** | −0.237 |
| Hybrid (map prior + residual trees) | 0.934 | 0.867 | 0.809 | 0.456 | 0.371 | 0.816 | −0.148 |

- HGB was ≈ 0 for every target. The likely cause is binning collapse on sparse inputs, where most parameters are 0. It is excluded.
- **Finding 1 (premise break):** the Table's response for this work is close to **additive in log-parameter space**.
  - The 177 single-edit renders alone predict multi-edit configurations at R² 0.89 for level, 0.87 for level range and 0.85 for level slope.
  - The causal knowledge the LLM critics lacked (their edits had ~0 effect) is in **one cheap perturbation map**.
  - Caveat: the slow, small-variance features (L/R correlation, brightness slope) and event density are not captured by additivity.
- Speed: scoring 20,000 candidates took 0.83 s, about 40 µs each, versus about 24 s per real render (≈ 6×10⁵× per evaluation).

## 2. Planning (top 3 verified with real renders)

Gain under the constraint; "fail" means no verified pick met the constraint.

| Target (constraint) | (a) map single edit, 177 | random renders, first 189 | (b) random renders, 480 | Map-additive plan (177 + 12) | Hybrid plan (657 + 12) |
|---|---|---|---|---|---|
| Level movement (level ±2 dB), dB | 0.1 | 4.6 | 4.6 | 3.1 (1/3 met) | 3.1 (1/3) |
| Brighter (level ±1 dB), Hz | 297.5 | 549.8 | 656.2 | **1558.2 (3/3)** | **1558.2 (3/3)** |
| Wider (level ±1 dB), Δcorr | 0.002 | 0.063 | 0.063 | fail (0/3, level +5 dB) | 0.058 (3/3) |
| Rising brightness (level ±2 dB), oct | 0.012 | 0.047 | 0.068 | 0.029 | 0.029 (2/3) |

- Map vs hybrid plan: the top-3 picks were identical for level movement and brightness. The world residual changed the picks only for width (where interactions stack gain and push level up).
- **Pre-registered verdict: Partial.**
  - It beats (a) on all 4 targets: level movement 31×, brightness 5.2×.
  - It beats (b) on only 1 of 4 (brightness, 2.4×).
- Cause:
  - One-shot random candidates (≤ 4 parameters), while the best random render touched 6 parameters.
  - Level prediction error at extreme configurations.
  - WM-1b (active loop) is pre-registered as the follow-up.

## 3. WM-1b active loop (pre-registered addendum): world rows not used; map 177 + 12 renders per target

| Target | WM-1b best (rounds 1→2→3) | Random, first 189 | Random, 480 | Map single edit | Constraint met |
|---|---|---|---|---|---|
| Level movement, dB | **4.8** (4.1→4.6→4.8) | 4.6 | 4.6 | 0.1 | 8/12 |
| Brighter, Hz | **2821** (1678→2267→2821) | 549.8 | 656.2 | 297.5 | 11/12 |
| Wider, Δcorr | **0.137** (–→0.105→0.137) | 0.063 | 0.063 | 0.002 | 4/12 |
| Rising brightness, oct | **0.076** (0.016→0.023→0.076) | 0.047 | 0.068 | 0.012 | 12/12 |

- **Pre-registered verdict: leap confirmed** (≥ random-189 on 4/4 targets, > random-480 on 4/4).
  - With 2.5× fewer renders (189 vs 480), the results are 1.04–4.3× better.
  - Versus single-edit reasoning (the map): 48× level movement, 9.5× brightness, 68× width, 6.3× rising brightness.
- Interpretation:
  - "Causal reasoning" for this domain is best done not by LLM verbal reasoning but by **single-edit perturbation + an additive prior + local active search with real renders**.
  - The LLM's role should move to stating the intent (target feature and constraints).
- **Limits (stated as-is):**
  - One work and one seed. Two more works (C-claude, C-renat) are running.
  - Constraints cover level only, so there are side effects:
    - Brighter also raises event density 0.87 → 2.25/s.
    - Wider also raises brightness 417 → 1220 Hz.
  - Musical quality is not judged here. That is creative judgement and a separate axis.
  - Next: an "isolated" target with tolerance constraints on every other feature.

## 4. Replication on two more works (same WM-1b procedure; random baseline = 189 random renders per work)

| Work | Level movement | Brighter | Wider | Rising brightness | ≥ random-189 |
|---|---|---|---|---|---|
| A (TC-01 piece 2) | 4.8 vs 4.6 | 2821 vs 550 | 0.137 vs 0.063 | 0.076 vs 0.047 | 4/4 |
| C-claude (A2) | 5.8 vs 4.7 | 3325 vs 1008 | 0.700 vs 0.109 | 0.192 vs 0.158 | 4/4 |
| C-renat (A2) | 4.3 vs 4.4 | 3547 vs 1441 | 0.011 vs 0.024 | 0.031 vs 0.033 | 1/4 (2 near-ties) |

- Across 12 targets, the method beats equal-budget random render search on 9.
- Brightness wins on every work (2.5–5.1×). Width varies by work (6.4× on C-claude, but 0.46× on C-renat).
- Versus single-edit reasoning (map): it wins on all 12 targets.
- The map base and the re-rendered base match exactly on every work (reproducible).

## 5. WM-1c side-effect-free targets on A (keep the other main features within tolerance)

| Target | Map single edit | Random 189 | Random 480 | WM-1c |
|---|---|---|---|---|
| Level movement | 0.1 | 0.1 | 0.2 | 0.2 |
| Brighter, Hz | 297.5 | 549.8 | 656.2 | **1208.7** |
| Wider, Δcorr | 0.0025 | 0.063 | 0.063 | **0.146** |
| Denser, events/s | 0.566 | **3.266** | 3.266 | 1.083 |

- Pre-registered criterion met: ≥ random-189 on 3/4 and > random-480 on 2/4.
- Under tight constraints, level movement is close to impossible for this work (no method went above 0.2 dB).
- Density loses to random search: one random configuration happened to raise only event density.

## Overall judgement
- Confirmed:
  - **For Table edits, the computation "single-edit perturbation map (≈180 renders) + additive prior + 3 rounds of active search with real renders (12 renders)" beats LLM causal reasoning and single-edit exploration by 6–68×, and beats equal-budget random search on 9/12 targets.**
  - Prediction R² is 0.87–0.95 on the main features.
- Not confirmed:
  - Universality (C-renat), musical quality, and cross-work generalization (each work needs its own map).
- Fusion design (next): the LLM / RENAT critic states only the intent. Intent → target feature and constraints → world-model planner → Table edit ops.
  - Same structure as the Table Typed Capability ABI and world graph.
  - No duplicate Table render engine: real renders are always done by the Table.
