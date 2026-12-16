# SYN-3 results (12-16 ~16:00 KST): stopped early; the exact float32 distance helps a little, tiered screening does not

- **Run:** test7 (seed 783), stopped at 69 of 100 targets. Two sandbox restarts froze the process.
  - Under the pre-scoring exclusion rule, 13 targets are excluded (any arm < 50 renders):
    10, 11, 12, 20, 25, 27, 30, 36, 37, 56, 61, 70, 75. **56 valid targets.**
  - Why it was stopped: the wall-clock comparison is unreliable in this sandbox. The CPU was also needed for LED-1, and
    the user deprioritised more-and-faster search (directive 14:01 §3).
  - This is a truncated test. The verdicts below hold only for these 56 targets.

| Arm | median MSS | median renders |
|---|---|---|
| RC (reference distance) | 4.865 | 472 |
| RC32 (same algorithm, float32 distance 2× faster) | 4.482 | 800 |
| RCT (34× cheaper screening tier) | 4.629 | 2257 |

- **RC32 < RC:** 37 vs 17, p = 0.009, median 7.9% lower. This meets the criterion (p < 0.01) on the truncated set:
  **the engineering speed-up is worth keeping.** The gain is in MSS only. JTFS showed that MSS refinement gains do not
  carry over to an independent measure, so this is not a perceptual claim.
- **RCT < RC:** 31 vs 23, p = 0.34. **RCT < RC32:** 21 vs 21. **Tiered screening rejected.** A 2.8× larger evaluation
  count than RC32 bought nothing, the same as in the pilot.
- **Consequence:** `fastmss.mss_exact` becomes the default distance. Screening is dropped. Search volume is not the
  lever, which is why the work moves to SYN-4 / LED-1 (structural decisions from observed residuals).
