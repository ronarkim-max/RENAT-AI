# PREREG — REV-2 (written 12-17 07:45 KST, before any REV-2 number was computed)

After REV-1 B failed (F-045: 2/6), REV-2 splits the two suspected bottlenecks and tests each alone. The pieces, ACE
originals, stems, notes, windows (15 × 4 s) and the identification rule stay as in REV-1: identified means the
distance to its own original is below the distance to every other ACE piece.

## REV-2a: structure channel alone (no new renders)
- Descriptor per window: the 12-bin chroma (librosa chroma_stft, mean over the window, L2-normalised) concatenated with
  the normalised onset-strength profile (16 bins).
- Inputs: the existing REV-1 B reconstructions (`*_recon.wav`) and the random-instrument arm (`*_randinst.wav`).
- **Primary:** recon identified in ≥5/6 pieces.
- Reading: if met, the transcribed notes and arcs carry piece identity and the REV-1 failure is a timbre problem; if
  not, the structure channel itself is too lossy.

## REV-2b: timbre inversion, then the REV-1 sound-space test
- Per piece and per role: start from the REV-1 nearest pool instrument; (1+12) evolution for 3 generations.
  - Mutation: log-normal ×exp(N(0, 0.3)) on continuous params; voices ±1; family may switch within the role's
    families with p = 0.2.
  - Fitness: cosine distance in the learned space between the candidate's 4 s solo demo and the mean z of the stem's
    3 loudest windows.
- Render the full piece with the inverted instruments and the REV-1 events and levels.
- **Primary:** identified in ≥5/6 (REV-1 B criterion, learned space).
- **Secondary:** the mean d(own) is lower than REV-1 B's 0.210.
- **Controls carried over:** the random-instrument arm (3/6).

Not claimed if met: that the piece is "understood". It means only that piece identity survives the round trip
through RENAT's own renderer.
