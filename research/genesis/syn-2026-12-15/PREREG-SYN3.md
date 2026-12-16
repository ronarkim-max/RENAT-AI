# SYN-3: is the bottleneck in the distance? Exact speedup and tiered screening at equal wall-clock (pre-registered 12-16, after 13:02 KST)

## Finding that motivates it (measured before this prereg)
I profiled SYN-2 RC on 5 test5 targets × 40 CMA candidates. A Faust render costs 4.6 ms per candidate and the
reference multi-scale spectral distance (`search.mss`) costs 62.8 ms, so **93% of search time is the distance**.
`scripts/syn/fastmss.py` adds two functions:
- `mss_exact`: float32, scipy.fft, both channels in one call, cached windows. On 160 candidates it takes 28.5 ms vs 55.2 ms,
  with relative error ≤ 4.6e-6 against `search.mss`.
- `mss_screen`: one scale (1024), hop 512, mid channel, 24 kHz decimation. It takes 1.6 ms (34× cheaper). On 4 targets
  its Spearman ρ against the reference is 0.78–0.985, and the reference-best candidate is always in the screen's top 8 of 40.

## Arms (30 s wall-clock each, same retrieval: model m2, top 8 retrieved, CMA on the best 2 retrieved programs)
- **RC**: SYN-2 RC unchanged (reference distance inside CMA, popsize 8).
- **RC32**: identical algorithm, `mss_exact` inside CMA. This is an engineering speedup only.
- **RCT**: tiered. CMA popsize 24 ranked by `mss_screen`. The top 3 of each generation get `mss_exact`, and only exact
  values decide the returned program.
Every arm reports `search.mss` of a fresh render of its returned program, so the reported number never comes from a cheap tier.

## Data
- Pilot: test4, first 20 targets.
- Main: **test7 (seed 783, new; generated after this prereg was written)**, the first 100 valid targets.

## Criteria (main run, paired over targets, two-sided sign test on targets where the arms differ)
- RCT < RC with p < 0.01 and median improvement ≥ 5% → **tiered screening confirmed**.
- RC32 < RC with p < 0.01 → the exact speedup alone is worth having (expected, but checked rather than assumed).
- RCT vs RC32 is reported. If RCT is not better than RC32, the gain is the cheaper exact distance, not the screening,
  and it is recorded that way.
- Independent check: JTFS distance (`scripts/syn/jtfs_eval.py`) on the returned programs of RC and RCT. This is reported
  only; it is not a criterion, because JTFS is too slow for all arms and targets.
- Renders per arm are reported, so "more evaluations" and "better per evaluation" can be told apart.

## Addendum (before any valid pilot result)
- The first pilot showed RC32 and RCT returning programs that rendered far worse than their search scores (target 2:
  96.1 and 83.0). The cause was the `program()` clamp bug (see the RESULTS-SYN2 correction), not the arms.
- Those 3 pilot targets are kept in `var/syn/syn3-pilot-buggy.*` and are not used.
- The pilot and main run restarted from scratch with the fix. Arms and criteria are unchanged.

## Pilot (test4, 20 targets, fixed code); the main run on test7 continues unchanged
| Arm | median MSS | renders |
|---|---|---|
| RC | 4.541 | 450 |
| RC32 | 4.383 | 739 |
| RCT | 4.386 | 1951 |

- RCT < RC: 8 vs 10 (p = 0.81). RC32 < RC: 10 vs 6 (p = 0.45). RCT < RC32: 4 vs 11.
- A 4.3× evaluation budget buys only about 3% in median distance. CMA inside a retrieved structure is close to
  saturation, so making the distance cheaper does not translate into better results.
- Together with the SYN-2 JTFS check (refinement is not confirmed by an independent metric), the evidence points to
  structure and the metric as the limit, not evaluation throughput.

## Exclusion rule, added before scoring the main run (12-16 15:53)
- The sandbox was restarted or suspended twice during the main run.
- A target is excluded when any arm made fewer than 50 renders in its 30 s, meaning the process was frozen rather than
  searching (for example target 75: 12–13 renders in every arm).
- Excluded targets are listed in the results.
