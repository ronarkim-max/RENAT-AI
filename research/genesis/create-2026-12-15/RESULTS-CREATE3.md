# CREATE-3, first run (12-16 16:51 KST): forms are no longer one template; description only, no aesthetic claim

Six pieces (seeds 22–27, `var/create/r22`–`r27`; specs and decision logs in `r/`).

| Piece | Cell in the learned plane | Sections | Boundaries (s) | Unresolved technical findings after 4 critique rounds |
|---|---|---|---|---|
| r22 | (5,1) | 3 | 0, 41.4, 57.2, 64 | last section nearly silent (−43 dB) |
| r23 | (0,5) | 4 | 0, 9.6, 17.8, 51.1, 64 | — |
| r24 | (0,0) | 3 | 0, 46.5, 54.9, 64 | master saturating |
| r25 | (4,5) | 3 | 0, 27.8, 46.0, 64 | — |
| r26 | (2,3) | 3 | 0, 13.9, 54.0, 64 | flat dynamics (all sections about −19.4 dB, against plan energies 3.3/2.0/3.6) |
| r27 | (3,0) | 4 | 0, 26.8, 35.4, 45.5, 64 | — |

- **Form diversity (description):** 6 distinct cells spread over the 6×6 plane (corners and interior), against one
  form for all six CREATE-2 pieces ("contrast"). Section counts are 3–4 and boundary placement varies widely (the
  first section runs from 9.6 s to 46.5 s).
  - The learned plane explains 40% of trajectory-feature variance, and all 36 cells were occupied.
- **Bias found:** no 5- or 6-section form was chosen. The per-cell quality (coherence + 0.5·contrast, with coherence
  as a minimum over sections) favours fewer sections. That is the same kind of objective pressure that homogenised
  CREATE-2, now acting on section count.
- **Technical failures:** 3 of 6 pieces keep a finding after 4 rounds. The critique (RENAT measurement) names the
  problem; the agent-written `revise()` does not fix it for these forms. Its fixes assume 4 sections with nonzero
  levels, and gain staging flattens planned dynamics.
- **No listening page yet.** Blind comparison against CREATE-2 would mix these technical defects with form.
  Order: fix the revision step for arbitrary forms (an agent-frame fix, logged as such), re-render, then publish
  the page.
- **Not RENAT's yet, logged:** the cell-choice rule (spread), duck, pan, hall, and the role-fit rule. The concept and
  intent → region mapping still needs listener answers; both earlier listening databases are empty.
- **Cause of r26's flat dynamics:** "air" is at level 1.0 in all three sections and has the highest gain after staging
  (1.66). This constant layer sets the loudness: sections measure −19.35, −19.41 and −19.49 dB whatever the gamma
  sharpening does (1.8 → 5.8).
  - The fix belongs to the frame: revise should lower a role that is constant across sections, and the form archive
    should not count such forms as contrasting.
  - Not applied yet; it is an agent-frame change and is logged as such when made.

## Frame v3 re-renders (agent fixes, 12-16 17:20–)
- **v3b** (quiet section → role levels ×2; constant full-level role ×0.5):
  - r23, r25 and r27 clean; r22, r24 and r26 not.
  - r22's level doubling combined with gamma 5.8 exploded: section 0 went from −40 dB to −7.6 dB. Levels above 1
    under gamma are unstable. Fixed in v3c with a per-section gain applied after gamma.
- **r24:** peaks stay at about 0.99 while RMS falls from −20 to −26 dB over three master reductions. One voice has a
  very large crest factor (transients). The critique lowers the master instead of naming the stem. The critique should
  measure per-stem peaks; not fixed yet.
- **r26** stays "flat" with the constant layer lowered as well (−20.9/−21.4/−21.3 dB). Each section has 2–3 voices at
  full level after gain staging, so energy differs by under 2 dB **by design**: this form contrasts **timbre**, not
  loudness.
  - The agent-written critique demands loudness contrast from every form. That is a second homogenising pressure,
    alongside the archive's few-section bias.
  - A RENAT-side critique should judge contrast in the dimension the form actually uses. Noted for the critique
    redesign, not patched.
- **v3c** (per-section gain after gamma) is rendering to `var/create/v3c`.
- **v3c result:** r23, r25 and r27 clean; r22 no longer has a silent section; r24 still saturating (stem crest
  factor); r22 and r26 flagged "flat dynamics".
  - All remaining findings are the two critique norms described above: loudness contrast demanded of timbral forms,
    and master-only peak handling.
  - Next for CREATE: replace the agent-written loudness norm with a form-relative critique, then publish the listening
    page with v3c.
