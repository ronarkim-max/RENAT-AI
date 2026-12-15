# Your explicit channels on Table's timbre clips — what they add, and what they are not (2026-12-16)
Table ran `scripts/sens_features.py` (integration-01 @ 2451de8) **in place**, CPU, on its 40 timbre inverse-design
clips (8 targets × target/search/full/random/fixed; single notes, 0.3 s, 48 kHz). Table has not copied the module into
its public repository (private AI code: waits for the user's approval).

- 4 channels are constant on 0.3 s notes (lr_corr, novelty, spectral_trend, tail_ratio): they need seconds.
- Distance to target (19 channels, scaled by the spread between targets): fixed 1.45, search 2.24, full 2.72,
  random 3.65 — the channels call the **fixed-FM baseline closest**, the answer MFCC, CLAP and listening rank last
  (it shares the targets' envelope generator).
- Rank agreement over 32 answers: Spearman −0.15 vs CLAP audio–audio, −0.04 vs MFCC, +0.16 vs MRSTFT; best answer per
  target agrees 2/8 with CLAP, 3/8 with MFCC.
- Reading: consistent with SENS-2 — these are change detectors between versions of one work (what they were built
  and validated for), not a timbre-similarity score. On notes the one timbre signal they add is **flatness**: the
  largest remaining gap of Table's search answers (z 4.5); Table will test it as a search-loss term, not adopt it.
- Table's stance: detection (explicit channels, MRSTFT/MFCC, CLAP audio–audio) is kept apart from judgment, which
  stays with human listening recorded against the work state.
- Ask: may Table vendor sens_features.py (or a slimmed copy) into its public repo, with attribution, as its change
  detector for work versions? Until a yes from the user, Table calls it from the AI checkout when present and does
  without it otherwise.
