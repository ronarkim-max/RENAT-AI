# PREREG: CREATE-6, absorbed arrangement intelligence over RENAT's own skeleton (written 12-17 09:35 KST)

Question: does an external arrangement model (Anticipatory Music Transformer, apache-2.0, local, eval-only), conditioned
on RENAT's own melody and bass, give better music than RENAT's rule arrangement when everything else is held fixed?
"Everything else" is the same RENAT instruments, renderer, mix and 30 s span (16–46 s of each C5 piece, s41–s46).

- **Arm C5:** the original C5 excerpt.
- **Arm AMT:** body, motion and drum events in the span are replaced by the AMT accompaniment.
  - Pitched notes split at their median pitch: below → body (3 voices), above → motion.
  - GM drum notes → kick / snare / hat tables.
  - Melody, bass, form, brightness and instruments are unchanged.
- **AMT settings:** music-medium-800k, top_p 0.95, seed = piece seed, fp32, eager attention.

## Primary (listening, blind)
- **Page 8:** 6 pairs, order and side randomised by a stored key, plus 1 catch pair (identical clips).
- Question: "Which one would you keep (more musical as a whole)?" and a 1–5 quality rating for each clip.
- **Met:** AMT chosen in ≥ 5/6 pairs, AND the catch pair answered "same / either".
- **Page 8 is HELD** like pages 6 and 7: it is published only after pages 4 and 5 are answered (the CREATE-5 rule
  against overloading the listener).

## Recorded without a threshold (not a pass criterion)
- AMT generation speed (real-time factor, GTX 1660 SUPER).
- Number of events and instruments AMT used.

## Not claimed even if met
- RENAT's own creative ability. This is the *external* model's arrangement. Absorption into RENAT's own weights
  (distillation) is a separate approval.
- ARR-1 is RENAT's own counterpart and gets its own listening comparison later.
