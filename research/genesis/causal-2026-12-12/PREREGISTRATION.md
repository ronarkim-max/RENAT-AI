# S-CAUSAL pre-registration: separating causal reasoning from perception and creative judgement (12-12 23:59, before any model is evaluated)

## Why
- In A2 the critics' edits did not move the sound. Claude in rounds 1–3 and the 4B in rounds 2–3 both failed this way.
- The causal map of piece 2 (A/work, Table renders of 177 single-parameter perturbations, `map-A.json`) shows why:
  - **Only `Bin.curve` meaningfully changes the level's movement (level range): +3.8 dB.** Every other edit is ≤0.1 dB.
  - The slew times and the LFO (drive) that both critics touched don't move the level at all.
  - So the failure is not that they couldn't hear it. It is that they couldn't infer which edit causes the change: a causal-reasoning failure.
- The three stages are measured separately:
  - **Perception:** S-PERCEPT.
  - **Causal reasoning:** S-CAUSAL, this test.
  - **Creative judgement:** A2 blind listening by a person.

## Items and truth
- Works: A (the original), C-claude, C-renat and B, each with its own map. Up to 4 targets per work:
  - louder, level_moves, brighter, darker.
- Exclusions, fixed now:
  - **Event density:** the onset detector also reacts to drone fluctuations; the measurement isn't valid.
  - **Stereo width:** the effects are about 0.01, at noise level.
  - **Items with too small a best effect:** level < 1 dB or brightness < 30 Hz.
- Score: where the chosen edit's actual effect ranks among all mapped edits (percentile; random about 0.5, best 1.0), plus the rate of picking a top-10% edit.
  - Random baseline measured: 0.507 / 0.06.

## Conditions (local server only, nothing sent outside)
- **graph:** typed work digest + measured current sound + target. The model has to infer the cause from structure.
- **map:** the above + the measured effect of every edit. An information condition: the answer is in the input.
- Models: 4B, 9B.

## Interpretation (fixed in advance)
- graph ≈ random and map ≫ graph: **the bottleneck is causal inference itself.** Supplying a measured causal map as a representation (a harness) is the immediate fix.
  - The map is a per-work exploration cost: 177 renders, about 60 min in the cloud. The next step is compressing it into a learned surrogate predictor (distillation).
- map ≈ random as well: the model can't use the evidence either. A capability gap.
- 9B − 4B (same input): the neural-capability difference.
- Rank correlation with the A2 blind listening result: is a good causal edit also a good piece? (creative judgement, separate)
