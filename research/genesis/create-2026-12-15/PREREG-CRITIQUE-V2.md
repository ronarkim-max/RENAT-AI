# CREATE critique v2: judge a piece against its own form and intent, not against one convention (pre-registered 12-16 19:05 KST)

User directive 18:25 §5: Claude-designed frames and critique rules must not limit diversity or impose one aesthetic.
Critique changes must be kept apart from earlier evaluations, with criteria stated beforehand.

## What changes (v1 stays as it was; every v1 result keeps its label)
- **Universal, because they protect any listener** (kept):
  - (T1) digital overload: near-clip > 0.1% of samples or peak > 0.985. The fix lowers the *stem* with the highest
    peak in that section, not only the master. v1's master-only fix left r24 saturated.
  - (T2) a section the form plans to sound (plan energy > 0.8) measuring below −40 dB.
- **Form-relative (new):**
  - (F1) loudness plan: only if the form's plan energy differs across sections ((max − min)/max ≥ 0.3), the measured
    section loudness must follow it (Pearson r ≥ 0.3). A form whose energy is flat by design is not asked for
    loudness contrast. v1 asked every form for ≥ 3 dB.
  - (F2) timbre plan: the form planned section-to-section differences in RENAT's sound space (the m2 embeddings of the
    planned role mix). The rendered sections, embedded with the same m2 audio encoder (centre 4 s of each section),
    must reproduce that pattern: Spearman ρ ≥ 0.3 between planned and realised pairwise section distances (sections
    ≥ 3). If not, the finding is reported; no automatic fix exists yet.
- **Demoted to observations (reported, never revised against):** v1's "harsh: loud and bright", "low end dominates"
  and "almost mono". These are conventions, not defects: an intended piece may be bright, bass-heavy or mono.
- **The revise step** acts only on T1, T2 and F1.

## Test (description of the frame's effect, not an aesthetic verdict)
- Re-render CREATE-3 r22–r27 with frame v3 and critique v2 (`var/create/v3d`).
- Report, per piece: v1 findings, v2 findings, and the F2 ρ.
- Expected if v2 works as designed: no form is forced toward loudness contrast it did not plan, and T1 is resolved
  in r24.
- Listener judgement is still the only aesthetic evidence. The listening page for CREATE-3 is published only once
  T1 and T2 are clean for all six pieces.
