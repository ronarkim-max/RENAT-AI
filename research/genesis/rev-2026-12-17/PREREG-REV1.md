# REV-1: can RENAT recover the structure of music? Calibration on known ground truth, then ACE (pre-registered 12-17 07:22 KST)

## A: calibration (ground truth known)
- **Input:** the 6 CREATE-5 pieces (`var/create/c5/s41`–`s46`). RENAT generated every note, so each role's onset and
  pitch table is known exactly. The events are regenerated deterministically from the saved seeds.
- **Pipeline (approved tools, offline):** Demucs htdemucs, 4 stems; Basic Pitch on every stem.
- **Measures:**
  - note onset F1 (±50 ms, pitch within ±0.5 semitone; mir_eval) of the union of transcribed notes vs the union of
    true notes (ground, body, motion, air; drums excluded);
  - per role, the best-matching stem's F1.
- **What it tells:** how much of a piece's *editable structure* this pipeline can recover where the truth is known.
  No pass/fail threshold: it calibrates. Recorded as measured.

## B: ACE pieces (no ground truth)
- **Same pipeline on ACE a1–a6:** stems, notes per stem, and the stem energy profile over time (layers and
  arrangement).
- **Reconstruction:**
  - map each stem's notes onto a RENAT instrument (the CREATE-4 family nearest in RENAT's sound space) and render
    with RENAT's engine;
  - measure the distance from the original in RENAT's learned sound space, per 4 s window. The reference arm is a
    random RENAT CREATE-5 piece.
- **Primary (pre-registered):** the reconstruction is closer to its own ACE original than to the other ACE pieces,
  per window, for at least 5 of 6 pieces (a paired, within-piece identification test).
- **Not claimed even if met:** that RENAT has "understood" the piece. It shows only that the extracted structure
  carries piece-specific information into RENAT's own rendering.
