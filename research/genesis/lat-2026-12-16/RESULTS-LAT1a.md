# LAT-1a results (12-16 20:40 KST): latent channel from frozen Gemma to RENAT's INV-4. C1 not met; C2 waits for S-v2

Prereg: `PREREG-LAT1-DRAFT.md`, LAT-1a section (19:37) plus the amendment (20:30). Run: `scripts/laws/lat1.py`.
Raw output: `lat1a-run1.json`.

## Sender cost (PC, GTX 1660 SUPER, Gemma partly offloaded to CPU)
- **L** (two read-outs per wish): 2,491 s for 1,260 wishes, **1.98 s per wish**.
- **S-v1** (generation): **12.5 s per wish**.

## Channel fidelity on the 60 test wishes (held-out templates and phrasings; chance 0.33 per key)

| | pace | regularity | memory | gain | step | drift | all six |
|---|---|---|---|---|---|---|---|
| L (adapter on latents) | 0.50 | 0.37 | 0.47 | 0.52 | 0.30 | 0.52 | 0.00 |
| S-v1 (JSON) | 0.23 | 0.37 | 0.50 | 0.33 | 0.33 | 0.33 | 0.00 |

- **S-v1:** 0 of 60 outputs contained JSON, and all 360 keys were unparsed. This is the harness failure in the
  amendment, not a measurement of the structured channel.

## Receiver success (INV-4, budget 100, exact out of 60)
| oracle (true categories) | L | L-deranged | L-zero | S-v1 |
|---|---|---|---|---|
| 27 | 8 | 4 | 5 | 5 |

- **C1: L > L-deranged, 7:3, p = 0.34. Not met.**
  - L is not distinguishable from sending nothing (L-zero 5).
  - The receiver's ceiling with a perfect message is 27.

## Why (diagnostic, adapter refit on 1,000 train wishes)
| split | per-key accuracy | all six |
|---|---|---|
| train fit | 1.0 | 1.0 |
| held-out rows, **same** templates | 0.83–0.97 | 0.48 |
| test, **new** templates and phrasings | 0.27–0.48 | 0.03 |

- The latent carries the wish well **within the phrasing family it was fitted on, but not across phrasings.** What the
  adapter learns is tied to surface form, not to the meaning that the categories name.
- This matches EMB-G: Gemma's nearest-neighbour attribute accuracy was 0.35.
- So information does transfer under information asymmetry, but only for phrasings like those seen in fitting.
  Under this design, **a non-verbal latent channel from this sender is not yet a better channel than structure.**

## Next
- **Score C2** when S-v2 (chat template, job 8-0017) returns.
- **Improving L needs phrasing diversity in the fitting set**, not a different layer (the 15:41 directive stopped
  layer and extraction variants):
  - paraphrases written by the sender itself, with no answer leakage (the categories come from the wish generator, not
    from the paraphrase);
  - or a receiver-side encoder trained jointly (LAT-1b).
