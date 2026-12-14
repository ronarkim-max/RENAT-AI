# INV-1 pre-registration: does program synthesis (Faust) expand the expressive range? (12-14 12:20, before measurement)

- Background:
  - Table origin/main supports Faust programs as nodes. Finding: Table's Faust kernels are instantiated with no imports, so **any program that needs math functions (sin/tan/exp: os.osc, fi.lowpass, fi.resonbp, dcblocker, etc.) produces silence** ("Import #0 module env"). This is to be passed to the Table team as a contract issue.
  - This experiment therefore uses only arithmetic DSP (phasor oscillators, one-pole filters with arithmetic coefficients, delays / combs / feedback, cubicnl, sample-and-hold noise LFO).
- Conditions (15 s per work, the same 7-feature summary with 5 s windows as WM-2):
  - (a) **Faust-QD:** MAP-Elites, 2,000 renders; 70% mutation of elites.
  - (b) Faust-random: 2,000 renders, no mutation.
  - (c) Table-primitive random patches (`random_patch.ts`): base renders of the first 2,000 WM-2 works (existing data).
- Descriptor grid: brightness 8 bins (150–9,000 Hz log) × level movement 6 × event density 6 = 288 cells. Silent works (< −60 dB) are excluded.
- Measures:
  - Occupied cells.
  - Cells (a) reaches that (c) never does.
  - Render cost (seconds per render).
- **Verdict:**
  - Expressive-range expansion confirmed if (a) occupies ≥ 1.5× the cells of (c).
  - Search contribution confirmed if (a) beats (b) by ≥ 1.2×.
  - Otherwise rejected.
- Separate axis: this is expressive range, not quality. Aesthetic judgement needs a blind listening test (to be added).
