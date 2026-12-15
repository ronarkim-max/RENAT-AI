# CREATE-1 prereg: a whole piece as one program; measured critique and revision; the user's blind listening as the judge (12-15 15:10)
## What is made (`scripts/create/piece.py`)
- A 64 s electronic / experimental piece, written as **one Faust program** (Table-native: an Act faust node, file `piece.act`).
- **Four voices**, taken from the rendered program corpus (feedback, physical models, resonators, reverbs, time-varying modulation). Roles (ground / body / motion / air) are assigned from **measured** descriptors: centroid, flux, steadiness, side energy.
- **Form:** one of accumulate / arch / contrast — four sections with crossfaded entrances and exits.
- **Space:** per-voice pan, slow pan motion, and a shared zita hall.
- **Causal coupling:** the motion voice's amplitude follower ducks the ground voice (sidechain).
- **Authorship, stated plainly:** the generator's structure (roles, forms, coupling, critique rules) was written by Claude. The program material comes from the generated corpus and is selected by measurement. This is **not** a claim of autonomous RENAT aesthetics.

## Critique → revision (automatic; technical integrity and plan conformance only)
1. **Explain the cause first:** each voice is rendered alone (stems), its loudness is measured where it is active, and gains are staged so every voice sits at the same level.
2. **Critique per section:** saturation, near-silence where the form calls for sound, harshness (loud and bright), low-end dominance, near-mono, dynamics not following the form or flat across sections.
3. **Revise:** master gain, master tone, section contrast, width. Re-render, up to 3 rounds. Every finding and revision is logged.

## Test: the user's blind A/B (the only aesthetic judge)
- 6 pieces (seeds 2–7: 2 per form). For each, **naive** (same material and form, no measurement or critique) vs **revised**, in random order with hidden labels.
- Questions per pair:
  - "Which is better?" (A / B / same);
  - each version rated 1–5 on sound quality and on interest;
  - free comment.
  Answers are stored in the listening page's database for the experience data.
- **Verdict:** critique and revision help if revised is preferred in ≥ 5 of 6 pairs, ties excluded (one-sided sign test p ≤ 0.11). With 6 pairs this is a weak test; we say so.
  - If naive is preferred in ≥ 3 → the critique rules hurt or are irrelevant to the listener; recorded as such.
- **Experience use:** the ratings and comments become the first preference data. Next: learn which measured features predict the user's preference, without pushing every piece toward one taste. Per-piece variety is kept by sampling forms and material, not by optimizing a single score.
- Listening page published (12-15 14:38): artifact 88b32d6a (owner only), db answers/p{n}. Labels are in `listen-key.json`; that file is not in the page. Loudness matched to -20 dB RMS: the naive versions were -6 to -12 dB RMS, saturating.
