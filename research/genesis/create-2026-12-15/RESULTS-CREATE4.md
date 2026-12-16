# CREATE-4 results (in progress; 12-16 21:23 KST)

Prereg: `PREREG-CREATE4.md` (20:58). Code: `scripts/create/music4.py` and `piece4.py`. Pieces: `var/create/c4/s31`–`s36`.

## Built
- **Six pieces**, 3–5 sections each, peaks ≤ 0.64, section RMS −26 to −18 dB.
- **Each role's instrument:** RENAT drew a cell of a QD archive over 32–48 rendered candidates in its learned sound
  space (brightness × flux, most novel per cell).
- **Form:** taken from the shared learned plane, as in CREATE-3.
- **Agent scaffold, labelled in each `decisions.json`:**
  - key, mode, bpm and chord progression;
  - motifs varied per bar;
  - brightness automation and risers.

## Proxy (declared, never a gate)
- **Within-section timbre evolution** (mean distance of 2 s RENAT-space embeddings from the section mean): CREATE-4
  **0.214** on average vs CREATE-3 v3e **0.145**.
  - Post-hoc observation: r27, the one CREATE-3 piece the listener called "somewhat processed", has v3e's highest
    value (0.204).
- **Rawness proxy:** not computed yet. Recorded as not measured.

## Listening page 4 (blind): artifact 1c1e4c7f, db answers4/c{n}, key in `listen4-key.json`
- **Pairs:** CREATE-4 s31–s36 vs CREATE-3 v3e r22–r27, loudness-matched to −20 dB RMS.
- **Deviation before publishing:** the per-pair coin (seed 4) put CREATE-4 first in all six pairs, which would
  unblind. It was replaced by a balanced 3/3 order with no run longer than 2 (seed 5). This rule does not depend on
  the audio.
- **Targets (pre-registered):**
  - (a) CREATE-4 preferred in at least 5 of 6 pairs;
  - (b) mean quality ≥ 3 **and** interest ≥ 3. (b) is the real bar.

## ACE-Step 1.5 2B turbo as a quality reference: first local outputs (23:43–23:48, offline, PC GTX 1660 SUPER)
- **Run:** fp16 (Turing; the code chose float16 although torch reports bf16 "supported"), DiT + text encoder + VAE
  offloaded to CPU between stages, no LM.
  - **About 66 s per 60 s piece** (RTF ≈ 1.1 on this GPU); VRAM peak 4.7–4.9 GB; initialisation 9.5 s.
  - 4 of 6 prompts succeeded. a5 and a6 ran out of CUDA memory (another process held VRAM) and are queued again as
    job 8-0042, which waits for 5 GB free.
- **Exploratory, post-hoc measurements** (not pre-registered; they describe what differs and do not judge quality).
  Data: `proxy-occupancy-dynamics.json`.

  | | spectral occupancy (share of bins within 30 dB of the frame peak, ≤ 10 kHz) | frame-level dynamics (p95 − p10, dB) |
  |---|---|---|
  | ACE a1–a4 | 0.06 / 0.17 / 0.10 / 0.12 | 15 / 28 / 48 / 52 |
  | CREATE-4 s31–s36 | 0.14–0.19 | 8–17 |
  | CREATE-3 v3e r22–r27 | 0.15–0.53 | 5–19 |

  - The spectrograms (ACE a2 and a3 vs CREATE-4 s32) show clean transients separated by space, sparse spectra and a
    clear section change in ACE.
  - CREATE-4 fills the whole band all the time.
  - **A hypothesis for CREATE-5, to be pre-registered:** spectral sparsity and transient/sustain contrast are what is
    missing, beyond the "raw waveform" fix. The listener decides.

## Listening page 5 (pre-registered 00:02, before building it): calibrating the scale with an external reference
- **Pairs:** ACE-Step a1–a6 (job 8-0042 generated a5/a6, each about 65 s) vs CREATE-4 s31–s36. Blind,
  loudness-matched to −20 dB RMS; order balanced 3/3 with no run longer than 2 (first seed ≥ 6 meeting it).
- **Purpose:**
  - (1) Check whether the listener's scale gives a strong open model at least 3, so the "3 = worth hearing" bar is
    reachable and meaningful.
  - (2) Measure the gap from RENAT's current work.
- **Reading, fixed now:**
  - If ACE averages ≥ 3.5 in quality and interest, the scale is valid and the gap is the measured difference.
  - If ACE also averages < 3, the bar sits above current open models for this listener; the next reference must be
    chosen with them.
- ACE's pieces are an external model's work, labelled as such in the key. They are never presented as RENAT's.
- **Published 00:03:** artifact a6984172, db answers5/c{n}, key in `listen5-key.json`.
  - Order seed 7, with rules fixed before publishing and independent of the audio: no run longer than 2, and not
    strictly alternating (seed 6 alternated perfectly and was skipped).
  - No sample clipped after loudness matching.
