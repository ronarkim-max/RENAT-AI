# DIFF-1 results: gradient path ineffective; batched CMA-ES dominates (12-14 19:55)

Solved targets (out of 20 per program, 100 total). Same 4 s wall clock per target, 2-core CPU shared with other jobs (identical conditions for every method).

| Program | Adam (grad) | Random | **CMA-ES** | Hybrid (screen → Adam) |
|---|---|---|---|---|
| saw→resonlp (cut, q, f0) | 2 | 0 | **6** | 0 |
| FM (f0, ratio, idx) | 0 | 5 | **8** | 0 |
| noise→resonbp (fc, q) | 12 | 4 | **20** | 17 |
| saw→lowpass→drive (cut, drive, f0) | 0 | 0 | **2** | 0 |
| AM + decay (f0, rate, dec) | 0 | 0 | **2** | 0 |
| **Total** | 14 | 9 | **38** | 17 |

- McNemar tests:
  - CMA vs hybrid: 21:0, p < 1e-5.
  - CMA vs gradient: 25:1, p < 1e-5.
  - Hybrid vs gradient: 7:4, p = 0.55 (no difference).
- Median loss: CMA 0.258, random 0.396, hybrid 0.473, gradient 0.837.
- **Verdict (per the prereg): "gradient-free better."** The gradient criterion (≥ 1.3× max(B, C) with p < 0.05) is not met.
- **Causes:**
  - Oscillator frequency and FM ratio make the log-STFT loss non-convex; this is the known DDSP failure, reproduced.
  - Gradient is only partly useful even for a single filter (12/20).
  - Batched forward (`jax.vmap` with 16 at a time) is efficient on CPU, so CMA spends 2,400–3,900 evaluations within the same time.
- **Engine-level confirmations (new assets):**
  - Faust → JAX (DawDreamer `-lang jax`) works on library DSP: resonlp, resonbp, lowpass, cubicnl, en.ar, lf_squarewavepos.
  - JAX autodiff matches finite differences.
  - Compiling one program takes 13–24 s (fixed cost).
- **Next decisions:**
  1. The practical reverse-design engine is **JAX batched forward + CMA-ES** (gradient as an option only).
  2. Instead of making the gradient useful, follow DDSP successors: pitch-invariant losses such as spectral optimal transport or sinusoidal parameterization, and neural initialization (amortized inference, a small network predicting initial parameters from the target).
  3. Not done yet: cross-check that the recovered solutions agree under the actual Table (V2-IMPL-25 fmath) rendering.

## Cross-check: JAX path vs actual Table (12-14 20:05)
- 4 programs at fixed parameters, 48 kHz, 1 s. JAX (DawDreamer Faust 2.85 `-lang jax`) vs Table `claude/v2-p0-03` Faust node (faustwasm + V2-IMPL-25 fmath).
- Normalized waveform correlation: saw→resonlp 1.0000, FM 1.0000, saw→lowpass→drive 0.9999, AM + decay 1.0000. Log-spectrum correlation 0.92–1.00; AM + decay is lower in the log domain of the silent stretches.
- **So the JAX surrogate is effectively identical to Table's execution semantics for the same Faust programs.** Parameters searched in JAX can go straight to Table (same original, same contract; no duplicate engine, since the JAX path is the official Faust compiler's other backend).
- Not compared: noise sources (seed conventions differ).
