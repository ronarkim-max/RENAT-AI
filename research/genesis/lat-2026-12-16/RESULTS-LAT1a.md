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

## C2 scored against S-v2 (chat template), 21:00
- **S-v2:** 60 of 60 outputs are valid JSON.
  - Per-key fidelity: 0.92 / 0.62 / 0.95 / 0.70 / **1.00** / 0.93; all six keys correct for 0.42 of wishes.
  - Cost: 8.6 s per wish.
- **Receiver exact:** S-v2 **21**/60, against L 8, L-zero 5 and oracle 27. S beats L 18:5 (p = 0.011).
- **C2: L is not preferred.**
  - L is cheaper (1.98 s vs 8.6 s per wish), but its success is far below S − 2.
  - **The structured channel stays.** S-v2 reaches 21 of the receiver's 27-wish ceiling.
- **Overall verdict:** with this sender and these phrasings, language is a far better channel than its latent.
  - The latent channel is cheaper and carries content within phrasings like those it was fitted on, but it does not
    generalise to new phrasings.
  - This is a negative result for "latent beats language" here. It is not a statement about latent channels in
    general.
  - What would test them fairly is LAT-1b: phrasing-diverse fitting with no answer leakage, or joint training with the
    receiver.
- **Cost note:** S's 8.6 s per wish is the GTX 1660 SUPER with CPU offload. What the network did at a 31× lower search
  cost (INV-4) is a separate matter from how much it costs to read the wish.

## LAT-1b: phrasing-diverse fitting (scored 23:55). C1b and C2b not met
- **Paraphrases:**
  - 300 train wishes gave 883 parsed rewrites, of which 846 were used (job 8-0018, 10.9 s per wish).
  - Recorded flaws: many rewrites switch language (English → Korean), and some drop or alter attributes (for example
    the pace phrase). Labels still come from the source wish, so part of the fitting set is mislabelled.
- **Latents:** job 8-0041, 883 paraphrases, about 1.5 s each.
- **Fidelity on the same 60 test wishes, L-b per key:**
  - pace 0.50, regularity **0.53** (L 0.37), memory 0.45, gain 0.38, step 0.30, drift **0.63** (L 0.52);
  - all six correct: 0.00.
- **Receiver exact:** L-b **9** (L 8), L-deranged 4, L-zero 5, S-v2 21, oracle 27.
  - C1b: L-b > deranged 8:3, p = 0.23. **Not met.**
  - C2b: S beats L-b 16:4. **Not met.**
- **Reading:**
  - Sender-written diversity helped two attributes a little and did not move the outcome.
  - A frozen read-out from this sender does not hold the wish's attributes in a form that a small adapter can read
    across phrasings.
  - That points to the *receiver-side, jointly trained fusion* in the absorption map (C2C-style), not to more
    read-out tuning.

## Diagnostic (02:30): other read-outs do not fix it
- The adapter was refitted on the same train wishes and tested on held-out phrasings, mean per-key accuracy:
  - EOL mid+last 0.444 (the LAT-1a choice);
  - mean-pooled mid+last 0.403;
  - mid 0.431;
  - last 0.400.
- None generalises across phrasings.
- **Conclusion for the LAT line:** this frozen sender holds the wish's attributes in its *computation* (the
  chat-template JSON gets 0.42 of wishes fully right), not in a static read-out that a small receiver can decode.
- A fair test of a non-verbal channel therefore needs one of two things:
  - **(a)** a **trainable sender side**: a small adapter or LoRA on the sender, trained jointly with RENAT's receiver
    on the task loss, as C2C trains its projector, which makes it GPU training on the PC;
  - **(b)** the sender's states **at its answer positions** (cheaper than a free-form answer if the answer is forced
    to a few tokens).
- Parked here with that design recorded. It is not pursued blind; it needs a PC GPU block.
