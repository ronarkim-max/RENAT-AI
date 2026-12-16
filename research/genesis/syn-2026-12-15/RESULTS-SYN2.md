# SYN-2 results: remembered structure + compile-once CMA is confirmed — the strongest sound→program method so far (12-16 14:00)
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
