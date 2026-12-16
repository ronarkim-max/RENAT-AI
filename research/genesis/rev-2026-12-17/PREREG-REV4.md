# PREREG: REV-4, recovering the production layer (written 12-17 08:45 KST, before any REV-4 number)

REV-3 located the loss in the production layer REV-1 discarded. REV-4 adds the recoverable part of that layer to the
REV-1 pipeline. Everything is computed from audio only: no truth is used for the reconstruction.
- **Time grid:** allin1 beats. 4 steps per beat; the step rate comes from the median beat interval; t0 is the first
  beat, and the render is padded so it is aligned.
- **Drum pattern from the Demucs drum stem.** Three bands with peak-picked onset envelopes sampled on the grid:
  - kick < 150 Hz;
  - snare 150 Hz–4 kHz;
  - hat > 6 kHz.
  A step fires where the band envelope exceeds its median + 1.5 × MAD and is a local maximum within ±1 step. Drop
  table: 1 where the drum stem's bar RMS > 10% of its max.
- **Drum gain:** chosen so the reconstruction's drums-to-rest RMS ratio equals the Demucs stems' drums-to-rest ratio.
- **Brightness automation:** the log spectral centroid of the mix per step, rank-normalised to 0.5–1.4 (music4's
  brightness range) and smoothed over 1 beat.
- **Kept from REV-1:** notes, instrument choice, level arcs, hall, pans and duck. Notes are re-gridded to the new
  step rate.

## Component accuracy on CREATE-5 (truth known; reported, no threshold)
- Step-level F1 for kick, snare and hat against the true drum tables (±1 step tolerance), with the grid offset
  removed through the allin1 phase.
- Spearman correlation of the recovered brightness against the true brightness table.

## Primary (two, reported separately)
- **P1 (C5, truth known):** REV-4 reconstruction identification ≥ 5/6, learned space (REV-1 rule). REV-1 on C5
  scored 3/6 (REV-3 R-all).
- **P2 (ACE):** REV-4 reconstruction identification ≥ 5/6, learned space (REV-1 B criterion; REV-1 scored 2/6).

Secondary: chroma+onset identification for both; mean d(own)/d(nearest other) ratio vs REV-1.

Not claimed even if met: understanding, or any creative gain. Reconstruction, transfer and originality are tested
separately (user directive 08:12). Identification shows only that the recovered layer carries piece identity.
