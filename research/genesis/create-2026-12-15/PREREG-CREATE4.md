# CREATE-4: fix the two causes the listener named (pre-registered 12-16 20:58 KST, before any CREATE-4 audio exists)

Evidence (listening page 3, user, 20:57): all pieces poor (quality 1.6/5, interest 1.4/5).
1. **"Raw sound, basic waveforms":** CREATE-3 voices are bare oscillators or impulse trains with light processing.
2. **"No flow, repetitive, monotonous":** every voice is a fixed-rate pulse loop, and sections differ only in level.

## What changes (only these two; the rest of the frame is kept)
### Material: processed instruments, no bare oscillator reaches the mix
- **Six instrument families** built from long-established synthesis recipes, absorbed rather than invented:
  - pad: unison detuned saws, slow filter, chorus;
  - pluck: unison, filter-envelope decay;
  - bass: saw plus sub, low-pass with envelope;
  - bell/keys: two-operator FM with decaying index;
  - lead: detuned pulse, vibrato, filter;
  - percussion: noise and tone bursts through band-passes.
- **Every voice:** amplitude ADSR per note, filter envelope, slow LFO, stereo width, a send.
- RENAT chooses each instrument's parameters by QD over its learned sound space, as in CREATE-3.

### Time: events and development within sections
- **Notes, not pulses:** a key and mode, a chord progression per section, and per-voice motifs on a step grid.
- **Variation by bar:** transposition to the chord, density and register changes, rests.
- **Automation within every section:** a cutoff or brightness curve (ramp, arc or random walk) and a density ramp.
- **Transition events at section boundaries:** a filter riser or a drop-out.
- The **form** (sections, which roles play where) still comes from the form archive. The **agent** writes the
  musical scaffolding rules (scales, progressions, the step grid). These are agent rules, labelled as such in each
  piece's decision log, and are absorbed common practice, not RENAT's own invention.

## Evaluation
- **Listening page 4 (blind, loudness-matched):** 6 CREATE-4 pieces (seeds 31–36) paired with 6 CREATE-3 v3e
  pieces in random order. Ratings, preference and comment as before.
- **Targets, stated now:**
  - **(a)** CREATE-4 preferred in at least 5 of 6 pairs;
  - **(b)** mean quality ≥ 3 and interest ≥ 3 for CREATE-4.
  - (b) is the real bar. Reaching (a) without (b) means "less bad", not good.
- **Proxies, reported and never used as gates:**
  - within-section timbre evolution: the standard deviation over 2 s windows of the learned sound-space embedding;
  - rawness: the share of energy in exact harmonic partials of a steady tone.
- **Out of scope:** this tests a classical-practice scaffold. Transformational creativity beyond it is a later
  question.
