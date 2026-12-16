# PREREG: REV-3 (written 12-17 08:25 KST, before any REV-3 number was seen)

User directive of 12-17 08:12:
- separate the errors of separation, transcription, timbre and arrangement;
- find out with fully known controls where a work's information is lost;
- verify the resampy substitute and the weight loader;
- strengthen evaluation on works whose distribution differs from training;
- absorb allin1 (approved 08:12 for official code and weights, local offline evaluation).

## Part 1: tool checks (PC job 9-0024)
- **Demucs loader.**
  - Record the kwargs the loader dropped, whether the safetensors header matches the sidecar, and the parameter count.
  - **Remix test:** re-separate the sum of Demucs' own four ACE stems (a1–a3). A correctly loaded model must return
    them. **Pass:** SI-SDR ≥ 10 dB on every stem of all 3. A random or mis-mapped model cannot do this.
- **resampy shim.**
  - Count resampy calls inside Basic Pitch for a 44.1 kHz input and a 22.05 kHz input.
  - Compare the 44.1 kHz notes with notes from the same audio pre-resampled by scipy polyphase (an independent
    resampler).
  - **Pass:** either resampy is never called, or the exact-note Jaccard is ≥ 0.9.

## Part 2: staged loss decomposition on CREATE-5 (everything known)
Truth:
- per-role true stems, rendered with every ducking key intact (they sum to the mix before the master tanh);
- true notes;
- true instruments, levels and spec.

| stage | measure |
|---|---|
| S-sep | SI-SDR of the best Demucs stem for each true role (and drums) |
| S-trans-oracle | Basic Pitch note F1 on the **true** role stem (perfect separation), per role |
| S-trans-real | REV-1 A numbers (Demucs, then Basic Pitch), per role |

Identification among the 6 C5 pieces uses the REV-1 rule (own distance < every other), in two descriptor spaces:
the learned sound space, and chroma + onset. The arms are re-renders that differ in exactly one channel:
- **R0:** true notes, true instruments, true levels. This is the exact spec, a sanity check that must be 6/6.
- **R-timbre:** true notes and levels, instruments from the REV-1 pool (nearest to the true stem).
- **R-trans:** oracle-separation transcribed notes, true instruments, true levels.
- **R-sep+trans:** Demucs-then-Basic-Pitch notes, true instruments, true levels.
- **R-arr:** true notes and instruments, but levels replaced by the Demucs stems' RMS arcs (the REV-1 arrangement
  channel).

No pass threshold: this is diagnostic. The stage where identification first drops below 5/6 is the reported locus of
loss.

## Part 3: allin1 (harmonix-all ensemble, 8 folds, MIT)
- **Setup:** allin1 runs in an isolated sandbox venv. madmom is built from git main and pinned by commit.
- **NATTEN substitute:** NATTEN has no wheel here, so RENAT's own pure-PyTorch implementation stands in
  (`scripts/a1/natten`). It passed brute-force window, bias and tensor checks (`test_natten.py`).
- **Demixed input:** the Demucs stems already produced (the same htdemucs model allin1 uses).
- **Truth on C5:** the beat grid is known exactly (beat = 60/bpm, from t = 0). Truth on ACE: only the prompted BPM.
- **Primary (shim and loader end-to-end):** beat F-measure (±70 ms, mir_eval) ≥ 0.8 on ≥ 4/6 C5 pieces, OR BPM
  within 4% (or within 4% of half or double) on ≥ 5/6 C5 pieces.
  - If not met, the failure is ambiguous (shim error or out-of-distribution synthetic music). It is reported as such
    and the shim is not used further.
- **Secondary:**
  - BPM agreement on ACE (prompt BPM vs detected, same tolerance);
  - C5 section-boundary hit rate (±1.5 s) vs the true form bounds;
  - the segment-label sequences reported.
