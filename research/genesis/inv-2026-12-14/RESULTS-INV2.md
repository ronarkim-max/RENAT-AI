# INV-2 results: rejected (12-14 19:10)

| Condition (2,000 renders, seed 0, same 288-cell grid) | Cells |
|---|---|
| (a) INV-2 full-library QD | **169** |
| (d) INV-2 full-library random | 160 |
| (b) INV-1 arithmetic QD | 190 |
| INV-1 arithmetic random | 159 |
| (c) Table primitives | 128 |

- Criteria: (a) ≥ 238 (1.25 × b) and (a) ≥ 1.2 × (d) = 192 → **both missed; rejected.** The full library covered *fewer* cells than the arithmetic grammar (169 < 190).
- Only 18 cells appear in (a) but not in (b); 9 appear in no earlier Faust run. Union of all Faust runs: 221.
- Cause analysis:
  - **The dynamic-range axis shrank.** Cells per level-range bin: (a) 43/41/34/26/20/5 vs (b) 40/34/37/35/28/16. Compressors, reverbs and phasers flatten dynamics, and the reverb/compression branches compress level variation.
  - 11.3% of renders were silent (level < −60 dB): physical-model excitations and reverb-only paths.
  - **Lesson:** adding expressive primitives (library breadth) does not expand the descriptor space (the variety of results). The grammar's distribution is pulled toward particular regions.
- What this experiment confirms: the Table V2-IMPL-25 fmath reuse path works end to end (2,000 renders, ok 99.9%, including zita, marimba and compressor). The value of library sounds (sound quality) is not measured by this coverage metric, so it is left to blind listening.
- Next: following the redesign plan, coverage QD on a fixed grid is scaled down. The direction moves to **reverse design** (matching the target sound and intent; Faust JAX/faustax/ADAC) and **open-ended invention with learned novelty and quality signals** (ASAL/OMNI-EPIC-style; a perception encoder instead of a hand-made grid).
