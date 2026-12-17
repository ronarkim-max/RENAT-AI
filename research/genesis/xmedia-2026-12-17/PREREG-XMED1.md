# PREREG XMED-1 (12-17): does the ALIFE-2 goal-directed search abstraction transfer to a 2nd medium (law composition)?

Written and pushed **before** any counted run. Code frozen at this commit: `scripts/xmedia/xmed1.py`.

## Why
- ABSORPTION-MAP-2 §C: an abstraction enters the shared cross-media library only if it helps in ≥ 2 media.
- ALIFE-2 (Lenia) found IMGEP-style goal-directed exploration + online forward-model ensemble beats MAP-Elites
  (5/5 seeds, ratio 1.21). XMED-1 tests the *same* search logic on RENAT's law-composition space.

## Medium (medium-specific parts, allowed by the task)
- **Executor:** depth-1 composition `genesis.compose.compose(P, i, a, j, b, o, s)` over the 1,061 memory parts,
  via `scripts/laws/e1_core` (`Lib`, `execute`; imported read-only). One `execute` = one simulation.
- **Cell:** the 6-key category combination `law_task.categories(desc)` of an accepted law, as an ordinal index
  vector in {0,1,2}^6 (729 possible). Not accepted = not viable, no cell.
- **Genome / mutation:** genome = (i, a, j, b, o, s). Mutation with "scale" k = resample k distinct fields uniformly
  in their domains.
- **Model input encoding:** [scaled descriptor of part i (9), of part j (9), a, b, onehot o (6), onehot s (3)],
  29-d in [0,1] (part descriptors min–max scaled over the 1,061 parts; no run data).
- **Continuous bin coordinate z** (analogue of `alife2.zcoord`): per key, piecewise-linear in the descriptor with
  category thresholds at k+0.5, clamped [−0.5, 2.5]; log-scale for pace (peak); memory is compound (a100 > 0.5 →
  long; else a25 < 0.2 → short; else medium). Checked: round(z) = cell on 139/139 accepted smoke laws.
- **Not used:** E1 sealed sets / exclusions / hash split. Nothing is excluded (exploration, not evaluation).

## Search logic = ALIFE-2 code path (faithful port, documented)
- `BATCH 50, WARM 300, E 8, NF 256, LAM 1e-2, NPAR 5, NPER 8` are **imported** from `scripts/alife/alife2.py`.
- `Ensemble` and `frontier` are ported, generalised only in dimensions (dx inputs, dz outputs, nb bins).
  `xmed1.py selftest` verifies the port reproduces `alife2.Ensemble` predictions and `alife2.frontier` draws
  **exactly** at dx=6, dz=4, nb=5 (both True).
- Only two adaptations: (1) σ ∈ {0.04, 0.08, 0.16} → {1, 2, 3} resampled fields (120 candidates/slot as in
  ALIFE-2); (2) RFF bandwidth multiplier √(6/29) so the kernel scale per unit input distance matches ALIFE-2 when
  going from 6 to 29 input dims (fixed by this argument, not tuned).
- Scoring: P(viable) × (0.5·mean_e exp(−‖z_e − goal‖²/2) + 0.5·fraction of members predicting an empty cell),
  model refit every batch on this run's sims only. Goals: empty frontier cells at L1 1–2 from filled cells.

## Arms (budget 3000 sims/seed, seeds 10, 11, 12, 13, 14, all arms equal budget)
- **R:** uniform random compositions.
- **ME (primary baseline):** MAP-Elites as `alife1.run` ME: 300 random warm-up; then uniform random elite
  (first-found genome per cell), resample 1 field.
- **G (primary):** the ported ALIFE-2 goal-directed arm.
- **ME2 (secondary):** ME with 2 resampled fields (the middle G scale, as ALIFE's ME σ = G's middle σ).
- **GN (secondary, ablation):** alife2 "GN": same goals/parents/scales, random candidate, no model.
- Duplicate genomes are not filtered in any arm (as ALIFE-1/2); unique-genome count is reported.

## Disclosed pilot (not counted)
- Smoke, seed 99, budget 600 (final code): distinct combos R 107, ME 102, ME2 109, G 128, GN 118. ~3–6 s/arm,
  peak RSS ≈ 100 MB. No parameter was changed after it.

## Primary (P)
G finds more distinct category combinations than ME at 3000 sims on **≥ 4 of 5** seeds, **and** the mean of the
per-seed ratios G/ME is **≥ 1.10**.

## Secondary
- **S1:** distinct combinations not present in RENAT's memory laws (114 memory combos): G vs ME and G vs R
  (same 4/5 & ≥ 1.10 rule; reported).
- **S2:** G vs R, distinct combos (same rule).
- **S3:** G vs ME2 and G vs max(ME, ME2) per seed (robustness to the ME mutation choice).
- **S4:** fine grid (each key's z split in 2 → 6 sub-bins/key) recount, G/ME.
- **S5 (no threshold):** GN vs ME and G vs GN (model vs goal-directed parents), viable fraction, unique genomes,
  post-warm-up new-cell rate, goal-hit rate, discovery curves.

## Interpretation rule (fixed now)
- **P MET** → the goal-directed search abstraction is a **candidate for the shared cross-media library**
  (it helped in a 2nd medium).
- **P NOT MET** → it **stays medium-specific** (Lenia only); F-entry in RESULTS. No re-tuning on seeds 10–14.

## Limits stated in advance
- The category grid is coarse (3 values/key) and the space may saturate quickly (R in the smoke already 107/729);
  saturation would compress ratios. That is part of the test, not a reason to change the grid afterwards.
- Depth-1 only; 9-d descriptor and thresholds are RENAT's existing ones.
- CPU budget: ~25 runs, expected a few minutes total at nice 19; E1 untouched.
