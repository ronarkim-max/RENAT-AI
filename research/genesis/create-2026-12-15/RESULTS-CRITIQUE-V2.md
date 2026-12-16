# CREATE critique v2 results (12-16 19:24 KST): judged against their own forms, 5 of 6 pieces clean; v1 would have forced changes on 5

Re-render of r22–r27 with frame v3 and critique v2 (`var/create/v3d`; decision logs in `v3d/`). v1's findings are
computed on the same final audio for comparison only; they did not drive any revision.

| Piece | v2 final findings | v1 findings on the same audio | F1 r (planned loudness range) | F2 ρ (planned vs realised timbre) |
|---|---|---|---|---|
| r22 | — | harsh; "dynamics do not follow the plan" | not checked (plan range 0.19, flat by design) | 1.00 |
| r23 | — | — | 0.97 (0.83) | 0.83 |
| r24 | **T1** overload (peak 0.987 after 3 stem reductions); **F2** ρ −0.50 | saturating; harsh ×2 | 0.98 (0.70) | **−0.50** |
| r25 | — | harsh | 0.84 (0.59) | 1.00 |
| r26 | — | **flat dynamics** | 0.90 (0.44) | 0.50 |
| r27 | — | harsh ×4 | 0.89 (0.72) | 0.71 |

- **The convention-driven pressure is gone:**
  - v1 would have revised 5 of 6 pieces, toward darker timbre (harsh ×7) and toward loudness contrast (r26).
  - Under v2 these are observations: 7 "loud and bright" notes are kept in the logs and never acted on.
- **F2 is a new measured ability, and it is not trivial.** In 5 of 6 pieces the rendered sections reproduce the
  timbre trajectory the form planned in RENAT's sound space (ρ 0.50–1.00). In r24 they go the opposite way
  (ρ −0.50). That is a real failure of realisation, found by measurement, not by a convention.
- **Gap in v2, found, not patched (pre-registered rules stay as written):**
  - F1 only checks forms that *plan* loudness variation.
  - r22 plans flat energy (range 0.19) but sounds very uneven: −20.9 / −3.0 / −16.7 dB, a 17 dB jump from one stem.
    v2 lets it pass.
  - A v3 rule would also flag unplanned loudness variation. It would be declared before use, like v2.
- **No listening page yet**, under the pre-registered rule (T1 clean in all six; r24 is not). r24's overload survives
  three stem reductions; the next diagnostic is per-stem crest factor in section 0.

## Addendum 20:02: cause of r24's overload, and staging v2 (declared before the rerun)
- **Diagnosis** (each stem rendered alone): `body` reaches peak 0.944 on its own in section 0, while its RMS is
  −49.9 dB.
  - Its expression is a compressor with a −75.9 dB threshold, so it is almost silent apart from clicks: crest factor
    about 50 dB.
  - The CREATE-1 staging rule matches stems by RMS, so it raised `body`'s gain to the 8.0 cap. The clicks then drive the
    master tanh into saturation.
  - The ×0.6 reductions cannot fix this: the clicks still saturate.
  - So the cause is the **staging rule**, not the form or the critique.
- **Staging v2** (`CREATE_STAGING=peak`, an engineering rule that protects T1, not an aesthetic one): the existing RMS
  target is kept, but a stem may not exceed −6 dBFS on its own before the master.
  - Each stem's peak and crest factor are logged in `stems_db`.
- **Rerun:** all six pieces with the same seeds, critique v2 and staging v2 → `var/create/v3e`. v3d results keep their
  label.
  - Listening-page rule unchanged: T1 and T2 must be clean in all six.

## v3e result (staging v2 + critique v2), 20:17
| piece | final peak | v3e section RMS dB | v3d section RMS dB | F1 r | F2 ρ | v2 findings left |
|---|---|---|---|---|---|---|
| r22 | 0.53 | −23.5 / −10.9 / −25.6 | −20.9 / −3.0 / −16.7 | (flat plan) | 1.00 | none |
| r23 | 0.62 | −25.9 / −26.4 / −18.6 / −19.2 | | 0.94 | 0.83 | none |
| r24 | 0.70 | −22.6 / −32.7 / −31.4 | | 0.95 | **−0.50** | F2 |
| r25 | 0.56 | −30.2 / −19.2 / −21.0 | | 0.68 | 1.00 | none |
| r26 | 0.66 | −22.0 / −19.9 / −22.0 | | **−0.98** | 0.50 | **F1** |
| r27 | 0.45 | −18.3 / −18.8 / −27.4 / −20.7 | | 0.76 | 0.71 | none |

- **T1 and T2 are clean in all six:** r24's overload is gone (peak 0.987 → 0.70).
- **Stems with crest factors of 47–51 dB** (r22 and r24 `body`, a compressor with a −76 dB threshold) are now held at
  −6 dBFS. They are near-inaudible clicks: a material-selection weakness, recorded and not hidden.
- **New failures, recorded as failures:**
  - **r26 F1:** the planned loudness contour [3.3, 2.0, 3.6] comes out inverted (r = −0.98). The revise lever, raising
    gamma 1.8 → 5.8, does not move it, so this revision rule is ineffective here.
  - **r22:** the plan is flat, but the result has a 12.7 dB unplanned jump. This is the v2 gap; a v3 rule is still
    to be declared before use.
  - **r24 F2 (timbre trajectory, ρ −0.50):** unchanged.

## Listening page 3: pre-registered here (20:18), before rendering the comparison
- **Question (directive 5):** do the convention-driven v1 revisions make the pieces better or worse than revisions
  relative to the piece's own form (v2)?
- **Pairs:** each seed 22–27 rendered twice with the same material, form and staging v2.
  - **v3e:** critique v2.
  - **v3f:** critique v1, which applies "harsh / flat / bassy / mono" revisions.
- **Blinding:** loudness matched to −20 dB RMS; A/B order by a fixed RNG (seed 3); key in `listen3-key.json`, never in
  the page.
- **Recorded:** preference, two 1–5 ratings and a comment.
- **Reading:** listener preference is the only aesthetic evidence. No verdict is drawn from fewer than 6 answered
  pairs.

## Listening page 3 published (20:42): artifact 6a055db8, db answers3/c{n}, key in `listen3-key.json`
- **v3f** (critique v1, same staging v2): T1 is clean too (peaks ≤ 0.65).
- **v1's convention revisions applied:**
  - master lowpass to 9.6 kHz in r22, r24, r25 and r27, and 5.76 kHz in r27;
  - gamma sharpening in r22 and r26;
  - `air` ×0.5 in r26.
- **r23:** v1 and v2 rendered identical audio, so its pair is a **catch pair** (an honest listener should answer
  "비슷함", i.e. similar).
- Loudness was matched to −20 dB RMS with no clipping beyond 3e-7 of samples.

## Listening page 3: answers (user, 20:54–20:57), unblinded with `listen3-key.json`

| pair (seed) | choice | means | quality A/B | interest A/B | comment (summary) |
|---|---|---|---|---|---|
| 1 (r22) | A | **v2** | 2/1 | 2/1 | both very poor |
| 2 (r23, catch) | similar | correct (same audio) | 2/2 | 2/2 | too repetitive, no flow; raw unprocessed sound, especially high frequencies |
| 3 (r24) | A | **v2** | 1/1 | 1/1 | raw sound; the basic-waveform feel is too strong |
| 4 (r25) | A | **v1** | 2/2 | 2/1 | raw sound again; the basic waveforms should go |
| 5 (r26) | similar | — | 1/1 | 1/1 | same reasons: no flow, heavy raw sound |
| 6 (r27) | A | **v2** | 3/2 | 2/2 | at least somewhat processed, but monotonous and repetitive; no professional-quality, varied, interesting staging |

- **Relative question:** v2 (critique relative to the piece's own form) was chosen 3 times and v1 (convention
  revisions) once; one non-catch pair was "similar".
  - The listener answered the catch pair correctly.
  - The direction favours v2, but with n = 4 decisive pairs it is not significant (p = 0.63).
- **Absolute verdict (more important, and recorded without softening):** every piece is poor. Quality averages 1.6/5,
  interest 1.4/5.
- **The two causes the listener named:**
  1. **"Raw sound / basic waveforms":** the material (invented macros: pluck, marimba, impulse, simple distortion)
     sounds like an unprocessed oscillator. Neither critique v1 nor v2 measures this.
  2. **"No flow, repetitive, monotonous":** sections are static loops with level changes. The form search optimises
     contrast and coherence **between** sections, but nothing makes a section evolve **within** itself, or creates
     events, development or staging.
- **Consequence:** CREATE's current frame cannot reach good or professional quality by changing critique rules. The
  bottleneck is (a) material quality and transformation depth, and (b) time structure within sections. The next
  CREATE work targets these two, with listener judgement as the evidence. Any automatic proxy is declared before use
  and reported as a proxy, not a verdict.
