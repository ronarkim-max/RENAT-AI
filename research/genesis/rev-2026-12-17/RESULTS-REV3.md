# RESULTS: REV-3 (PREREG-REV3.md)

## Part 1: tool checks (PC job 9-0024, `rev3verify.json`)

**Demucs loader**
- No kwargs were dropped. The safetensors header (klass, args, kwargs) matches the sidecar exactly. The model has
  41,984,456 parameters and loads with strict=True.
- Remix test (SI-SDR of the re-separated stems against Demucs' own stems), in dB:

| piece | drums | bass | other | vocals |
|---|---|---|---|---|
| a1 | 1.1* | 35.4 | 32.0 | −2.6* |
| a2 | 30.7 | 24.4 | 21.2 | 0.1* |
| a3 | 23.6 | 21.3 | 15.8 | −2.5* |

  `*` marks stems that are near-silent in these pieces (−54 to −67 dB; a1 drums −53.8 dB).
- **By the letter of the prereg ("every stem ≥ 10 dB"): NOT MET.**
  - Every audible stem passes, at 15.8–35.4 dB; every failure is a near-silent stem.
  - SI-SDR on a stem with no content is undefined in practice.
  - The criterion should have excluded silent stems. That is a prereg defect, recorded, and not re-scored as a pass.
  - Substantively the loader is correct: a mis-loaded network cannot return 35 dB reconstructions.

**resampy shim: PASS**
- Basic Pitch never calls resampy: 0 calls at 44.1 kHz and at 22.05 kHz. librosa 1.0.1 resamples with soxr, so the
  shim only satisfies an import.
- Notes from the 44.1 kHz path vs audio pre-resampled by scipy polyphase: exact-note Jaccard 0.91 (348 vs 349 notes).

## Part 2: staged loss decomposition on CREATE-5 (full truth)

True role stems were re-rendered with every ducking key intact. Their sum before the master tanh reproduces the
mix: relative residual 0.0002–0.016.

**Separation (best Demucs stem per true role, SI-SDR dB, s41–s46):**

| role | SI-SDR range (dB) | stem |
|---|---|---|
| drums | 5.3–19.9 | drums |
| ground | −1.0–19.1 | bass |
| body | −5 to +6 | other |
| motion | −7.5 to +2.3 | other |
| air | −21 to −4 | other |

body, motion and air are merged into "other". Separation works only for drums and bass.

**Transcription on perfectly separated stems (oracle separation):**
- Mean union note F1 is **0.241**, against 0.145 through Demucs.
- So transcription alone loses about three quarters of the notes even with perfect separation, and separation adds
  the rest.
- By family:
  - plucks transcribe well (s42 motion pluck: 0.95);
  - pads fail on onsets (attack 0.2–1.5 s cannot meet ±50 ms);
  - bells and perc fail on pitch (inharmonic FM ratios).
- Audibility of the truth was checked: section levels and drops change nothing.

**Identification arms (one channel replaced, everything else true; learned space / chroma+onset; ratio = mean
d(own) / mean d(nearest other), lower is better):**

| arm | learned | chroma | ratio (learned) |
|---|---|---|---|
| R0 exact spec | 6/6 | 6/6 | 0.06 |
| R-timbre (pool instruments) | 6/6 | 6/6 | 0.45 |
| R-trans (oracle-separation notes) | 6/6 | 6/6 | 0.35 |
| R-sep+trans (Demucs notes) | 6/6 | 5/6 | 0.37 |
| R-arr (Demucs RMS arcs as levels) | 6/6 | 6/6 | 0.19 |

No single channel breaks identity. Timbre costs the most margin and the level arcs the least.

**Diagnostic, not preregistered (added after the arms): compounding.**

| arm | learned | chroma | ratio |
|---|---|---|---|
| R-all = the full REV-1 pipeline applied to C5 | **3/6** | 4/6 | 1.03 |
| R-all + true global channels | **6/6** | 6/6 | 0.57 |

- The full pipeline reproduces the ACE failure on music whose truth is known (3/6 vs ACE 2/6).
- Restoring only the global channels restores identity completely. Those channels are:
  - the drum pattern;
  - brightness automation;
  - the riser;
  - hall, pans, ducking and stem gains.
- **The locus of loss is the production layer REV-1 threw away** (drums dropped, brightness flat, fixed hall/pan/mix),
  not the notes.

## Part 3: allin1 (official code at commit 18e78903, weights at HF revision 379e5fd0, MIT; NATTEN = RENAT shim)

| | C5 (truth) | ACE (prompt BPM) |
|---|---|---|
| BPM within 4% | **6/6** | **6/6** (96→97, 110→109, 124→122, 126→125, 100→100, 90→90) |
| beat F (±70 ms) ≥ 0.8 | **4/6** (0.99, 1.0, 1.0, 0.92; s46 0.70; s41 0.19) | (no beat truth) |
| section boundaries (±1.5 s) | 9/15 | labels reported in `rev3allin1.json` |

**Primary: MET.**
- The shim and the loading path work end to end, including on synthetic music unlike Harmonix pop.
- Off-beat control: shifting the truth by half a beat gives F = 0 everywhere, so the beat hits are phase-correct.
- s41 failure: the detector placed only 3 downbeats in a sparse, drum-light piece. Not explained further.
- The whole ensemble is 8 × 1.4 MB, about 15 s per minute of audio on 2 CPU cores.

## Consequences
1. Absorb the production layer: drum pattern, brightness and filter automation, effects and mix. The note layer
   carries less identity than these. allin1 now supplies the time grid (beats, downbeats, sections) to hang them on.
2. Transcription on synthetic timbres is the weakest analysis link. A stronger external transcriber (MuScriptor,
   reported note F1 60 on real mixes) is worth evaluating, but its weights are CC BY-NC and gated, so evaluation only.
3. Next (REV-4, preregistered separately), using allin1's grid on C5 (truth) and on ACE:
   - drum-pattern transcription from the Demucs drum stem (band-split onsets);
   - brightness trajectory;
   - section form;
   - then re-identification.
