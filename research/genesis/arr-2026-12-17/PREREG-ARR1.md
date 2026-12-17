# PREREG: ARR-1, RENAT's own arrangement and texture network trained on PDMX (written 12-17 09:00 KST, before any data was read)

Approval: 12-17 08:45 (PDMX for training RENAT's own model). PDMX is a CC BY 4.0 package of public-domain / CC-0
scores. Only songs **without** a license conflict (`license_conflict` false) are used.

Why: REV-3/4 located a work's identity in the arrangement and production layer, and RENAT's arrangement is
rule-based (music4.compose_events). ARR-1 replaces the rules with a learned, extremely small network.

## Data
- PDMX MIDI. Keep 4/4 (or unspecified) files with ≥ 2 pitched tracks, ≥ 16 bars, and no license conflict.
- Up to 24,000 songs, up to 128 bars each.
- Split by a hash of the file path: 90% train, 5% validation, 5% test. The test songs are never seen.
- A separate **genre hold-out:** every song whose PDMX genre is one fixed genre (chosen as the largest genre not in
  the top 2, fixed before training) is removed from training. This is the OOD test.
- **Bar frame** per role (ground, body, motion, air: pitched tracks ranked by median pitch; plus drums):
  - active;
  - density bucket (5);
  - polyphony bucket (3);
  - register bucket (7);
  - rhythm class: the 16-step onset mask clustered into 32 classes by k-means on the train split only.
- **Token per role per bar:** inactive, or (density, polyphony, register, rhythm). Vocabulary is built on train.

## Model (RENAT's own)
- A GRU over bars:
  - input: embeddings of the previous bar's 5 role tokens, plus bar-in-4, bar-in-8, bar-in-16 and song progress;
  - output: 5 independent softmaxes for the next bar.
- Hidden 192, parameters ≤ 1.5 M. Adam, 6 epochs, sandbox CPU (2 cores).

## Tests (each separate)
- **T1, transfer to unseen songs (understanding of arrangement, not memory).** Test-set bits per role-bar.
  - **Primary:** the GRU beats the best of three baselines by ≥ 5% (lower bits):
    1. unigram;
    2. repeat-previous-bar (smoothed: p(same) estimated on train, rest unigram);
    3. order-2 Markov per role with backoff.
- **T2, OOD genre.** The same comparison on the held-out genre.
  - **Primary:** beats the best baseline by ≥ 3%.
- **T3, originality and structure of generated plans.**
  - Sample 200 plans of 32 bars (temperature 1.0) from the GRU and from the Markov baseline.
  - **Novelty:** the fraction of generated 8-bar windows (all roles) that appear verbatim in train.
  - **Structure:** the 4- and 8-bar self-similarity (fraction of bars equal to the bar 4 / 8 earlier). Compare to the
    test set's values.
  - **Primary:** GRU verbatim-copy rate ≤ 5%, AND its |structure − test| is smaller than Markov's on both lags.
- **Not claimed even if T1–T3 pass:** better music. Quality needs listening (CREATE-7, a separate prereg, rendering ARR
  plans through RENAT vs the rule arrangement).

## Deviation (12-17 09:12, before any test number was seen)
- The first run built a 3.51 M-parameter net: the untied output head was 5 × 3360 × 192. That breaks the ≤ 1.5 M
  rule, so the run was killed after epoch 0. Only its validation bits (5.105) were seen, no test or OOD value.
- The head is now tied to the input embedding (per-role H → E projection, E = 48, shared E × V), with an assert on
  ≤ 1.5 M.
- The vocabulary turned out to be 3,360 tokens. The data filter (4/4 only, as preregistered) kept 8,138 songs: train
  7,088, val 405, test 359, OOD (folk) 286.
