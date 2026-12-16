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

## Addendum 20:10: cause of r24's overload, and staging v2 (declared before the rerun)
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
