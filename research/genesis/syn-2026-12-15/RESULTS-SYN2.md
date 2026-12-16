# SYN-2 results: remembered structure + compile-once CMA is confirmed — the strongest sound→program method so far (12-16 12:15)
test5 (seed 781, 100 new targets), 30 s per arm on one CPU thread, MSS (lower is better).

| Arm | median | mean | exact (MSS < 1.5) | < 3 | renders in 30 s |
|---|---|---|---|---|---|
| evoT (evolution, recompile every candidate) | 6.05 | 6.41 | 0 | 2 | 129 |
| retr8 (memory) | 5.54 | 5.84 | 8 | 17 | 8 |
| **RC (memory → compile-once CMA)** | **4.62** | **4.84** | **9** | **22** | **301** |
| RCS (RC + structural mutations) | 4.85 | 4.94 | 9 | 19 | 327 |

## Verdicts
- **Parameter tuning on remembered structures works:** RC < retr8 — better on **82 of 82** targets where they differ (the other 18 tie: their structure could not be safely parameterised or was already exact). p = 4e-15. **Confirmed.**
- **Structure + parameter beats blind evolution at equal time:** RC < evoT on 94/100, p = 1e-15. **Confirmed.**
- **Discrete synthesis adds to it:** RCS vs RC, 40/93, p = 0.21. **Rejected.** Random structural mutation of the incumbent wastes time that CMA uses better. Structure must come from memory or a model, not blind mutation.
- **Throughput:** at equal wall-clock RC renders 2.3× as many candidates as evoT (301 vs 129).
  - The per-candidate render speed-up from compile-once is 12–51×. Most of the remaining time is the MSS metric itself (3 STFT resolutions × 2 channels), which is the next 2–5× to remove: cache the target's spectra and use one fused resolution during search.

## Meaning
- This is the first method that turns RENAT's memory gain into a large quality gain: a median MSS drop of 0.92 vs memory alone and 1.43 vs evolution, at the same time and the same CPU.
- It is a real fusion of a learned perceptual memory (neural; which structure) with exact numerical optimisation (CMA; DIFF-1 already showed CMA > gradient here) and real execution feedback.
- The neural part does not imitate the optimiser; each does what it is good at. This is the 12-16 directive's "neural + algorithm, not tool calls" in measured form.

## Correction (12-16, between 13:02 and 14:00): logged programs did not always reproduce the reported distance
- **Bug:** `Compiled.program()` wrote slider values back without the clamp that the slider applies (`setx` clipped,
  Faust `hslider` clamps to its range) and rounded to 4 decimals. A logged RC program could therefore sound different
  from the one that was scored. It was found during SYN-3, when the new arms re-render their returned program.
- **Size** (`scripts/syn/repro_check.py`, `syn2/repro.json`):
  - RC: 10 of 100 logged programs do not reproduce within 1%. The median reported distance is 4.618; the median of
    fresh renders is 4.702.
  - RCS: 3 of 100. retr8 and evoT: 0.
- **Verdict re-checked on fresh renders:** it still holds. RC < retr8 on 80 targets vs 2 the other way (p = 1.4e-21);
  RC < evoT 92 vs 8 (p = 3e-19).
- **Fixed:** one mapping `Compiled.value()` now serves both the slider and the written program, with 6 significant
  digits. In 60 random settings at σ=1, mismatches went from 8 to 0.
- **Effect on SELF-1:** its trace programs came from the same `program()`, so some (program, sound) pairs were
  mislabelled. SELF-1 stays rejected, but this is a confound and is recorded here.
- The JTFS re-scoring renders the logged programs, so it measures the fresh sound.

## Independent check: JTFS distance (12-16, before 14:00)
`scripts/syn/jtfs_eval.py` uses Kymatio main 50d7461. It computes joint time–frequency scattering, J=9, Q=(8,1),
J_fr=3, mid channel, first 2.048 s at 16 kHz, and log1p L2/√dim. It re-renders each arm's logged program for all
100 test5 targets. Data: `syn2/jtfs.json`.

| Arm | median JTFS |
|---|---|
| evoT | 0.0325 |
| retr8 | 0.0153 |
| RC | 0.0146 |
| RCS | 0.0165 |

- **retr8 < evoT** on 91 targets vs 8 (p = 6e-19), and **RC < evoT** on 95 vs 2 (p = 6e-26). The retrieval gain holds
  under an independent metric.
- **RC vs retr8 is not confirmed by JTFS:** 43 vs 37, p = 0.58. The CMA parameter refinement improves the multi-scale
  spectral distance it optimises (80 vs 2), but not this independent measure. On RC outputs, the Spearman ρ between the
  fresh MSS and JTFS is only 0.10.
- **Honest reading:** the confirmed SYN-2 effect has two parts.
  - Memory retrieval over random evolution is robust.
  - Continuous refinement over retrieval is, on present evidence, specific to the metric being optimised. It may be
    partly fitting the MSS, so "SYN-2 confirmed" holds only for the MSS distance.
  - This applies to SYN-3 as well. Its gains are in MSS, and JTFS remains a reported check.
- **Next step:** optimise against a distance that agrees with independent measures (for example a multi-resolution
  distance with JTFS-like modulation features computed cheaply), or a weighted mix of the two, and test refinement
  again.
