# INV-2 prereg: Faust program synthesis over the full standard library (12-14 18:15, before measurement)

## Change (cause: the INV-1 grammar was confined to arithmetic DSP)
- Table V2-IMPL-25 (`claude/v2-p0-03`, shared `renat-fmath` module) makes sin/tan/exp-based library code run. It is reused, not reimplemented: `act_batch.ts` calls Table's `lowerActReady`.
- A main-based Table returns `ok:true` with silence for the same program, a V2-IMPL-26-type failure (zita and marimba measured at RMS 0.0).
- Added grammar (`FQD_LIB=full`): sources os.osc, pm.marimba, pm.ks, a 4-band resonbp modal bank; processors fi.resonbp, re.zita_rev1, co.compressor, pf.phaser2, ve.autowah, and fi.lowpass/highpass (2nd order).

## Comparison (same 288-cell descriptor grid, same fitness, 2,000 renders, seed 0)
| Condition | Source |
|---|---|
| (a) INV-2 full-library QD | new run |
| (b) INV-1 arithmetic QD | existing 190 cells |
| (c) Table primitives | existing 128 cells |
| (d) INV-2 full-library random (2,000, no mutation) | new run |

## Verdict
- **Expressive range expanded:** (a) ≥ 1.25 × (b), i.e. ≥ 238 cells, **and** (a) ≥ 1.2 × (d).
- Count separately the cells reachable only by (a), which neither (b) nor (c) reaches.
- Quality is not judged by these numbers. Pairs from cells shared by (a) and (b) go to a separate blind-listening artifact, judged by a person.
