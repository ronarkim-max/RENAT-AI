# SENS-2 results: rejected — the learned encoder does not beat the explicit channels (12-15 14:40)
- Training: 113 works × 13 SENS-1 interventions, halves A/B as positive pairs (InfoNCE). Encoder 534 → 128 → 64, ~77 k parameters. CLAP: larger_clap_music a0b4534 on the PC; 4,702/4,704 embedded, 2 empty halves skipped (F-041 follow-up).
- Test: 20 never-seen works × **6 never-trained interventions**. Fraction = intervention distance / between-work distance (≥ 0.10 = sensitive).

| Intervention | CLAP | Explicit 22 | Learned (CLAP ⊕ explicit) |
|---|---|---|---|
| bitcrush | 0.064 | 0.538 | 0.577 |
| chorus | 0.033 | 0.547 | 0.380 |
| gate 4 Hz | 0.217 | 1.816 | 0.918 |
| highpass 400 Hz | 0.045 | 0.458 | 0.268 |
| ping-pong delay | 0.012 | 0.407 | 0.234 |
| pitch +3 st | 0.452 | 0.317 | 0.456 |
| **sensitive (≥ 0.10)** | 2/6 | **6/6** | **6/6** |
| median fraction | 0.054 | **0.498** | 0.418 |

## Verdict
- Sensitive to ≥ 5/6 new interventions: met (6/6).
- Better than both inputs: **not met.** It ties the explicit channels on count and is lower on median fraction (0.418 < 0.498). It beats CLAP alone (6 vs 2).
- **Rejected as specified.**

## What it means (no overstatement)
- On *detecting* differences, the 22 hand-designed channels (time order, rhythm/modulation, space, dynamics, micro-timbre) already reach all 6 held-out interventions. A learned fusion with CLAP adds nothing for detection.
- CLAP remains blind to chorus, highpass, ping-pong and bitcrush at these strengths. That is SENS-1 confirmed on new interventions and new works.
- Sensitivity is not judgment: a representation can notice everything and still not know what matters. The next sensory steps are the other three axes the user named:
  1. **explain cause** — sound → program, in progress as SYN-1;
  2. **modify toward a goal** — SYN-1 search;
  3. **judge / create** — needs human listening data; no automatic score is accepted as aesthetic quality.
- For Table: the explicit channels (`scripts/sens_features.py`, numpy/scipy, CPU, about 0.3 s per 10 s clip) are a candidate shared observation module. They fill the gap of CLAP-only perception. Offer to the Table team rather than duplicate.
