# DIFF-1 prereg: reverse design of continuous Faust parameters — gradient vs gradient-free vs hybrid (12-14 19:35)
Redesign plan §4-2 / Table CREATIVE_INTELLIGENCE_EXECUTION §4 "narrow demonstration first".

## Absorbed and reused
- **Faust → JAX:** the Faust 2.85 `-lang jax` backend bundled in DawDreamer 0.9.0 (pip). GPL-3.0, so it runs only in an isolated venv for local research and is not distributed.
- faustax (MIT) uses the same approach with pre-generated NNX modules. This experiment does not reimplement it; it uses the official Faust backend.
- **Gradient check (done):** on saw→resonlp, d loss/d cut by JAX autodiff = −8.583e−5 vs central finite difference −8.580e−5 (match).

## Setup
- 5 Faust programs (2–3 continuous parameters each): saw→resonlp, FM, noise→resonbp, saw→lowpass→drive, AM + decay envelope. 20 random targets each, 100 in total. 16 kHz, 0.5 s.
- Loss: multi-resolution (256/512/1024) log-magnitude STFT L1.
- **Same wall clock per target: 4 s** (compile time recorded separately).
  - (A) Adam multi-start.
  - (B) random search (batched forward).
  - (C) CMA-ES.
  - (D) hybrid: random screening 25% + Adam from the top 2.
- Success: every parameter within 5% relative error (log params) or ±0.05 of the range (linear params).

## Verdict
- **Gradient effective:** (A) or (D) solves ≥ 1.3× as many as max(B, C), and McNemar p < 0.05.
- **Gradient-free better:** the reverse.
- Report failure types (non-convexity: oscillator frequency and FM ratio are known DDSP difficulties).
- Follow-up check (after this pilot): render a few recovered solutions in the actual Table (V2-IMPL-25 fmath path) and compare spectral distance to the target, to confirm the JAX path and the Table path agree.
