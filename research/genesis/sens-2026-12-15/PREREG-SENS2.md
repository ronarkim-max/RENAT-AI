# SENS-2 prereg: a learned RENAT perceptual encoder (CLAP ⊕ explicit channels) and an independent sensitivity test (12-15 10:10)
- **Training stimuli:** new works (random patches 17510–17589 = 80, Faust elites 2 = 40 more), the SENS-1 interventions (13) as augmentation.
- **Independent test:** works never used (random patches 17600–17619 = 20, Faust elites from a different rank range), with **interventions never used in training** (chorus, bit reduction, +3 semitone pitch, 4 Hz gate, 400 Hz highpass, ping-pong delay).
- **Model:** input = CLAP 512 ⊕ explicit 22 (normalized); a 2-layer MLP → 64-d (a few tens of thousands of parameters). Contrastive objective: two random crops of the same work and same intervention are close; the same work with a different intervention, or a different work, is far (the "notice expressive differences" objective).
- **Measurement:** the SENS-1 criterion on the test set (the fraction of the between-work distance that each intervention moves; ≥ 10% = sensitive). Compared with CLAP alone and explicit channels alone.
- **Verdict:** the learned encoder is sensitive to ≥ 5 of 6 new interventions **and** outperforms both inputs (CLAP alone, explicit alone) in sensitivity count or median fraction.
- Not claimed: aesthetic quality. Sensitivity (the ability to notice a difference) only.

## Addendum (12-15 10:45, before any SENS-2 embedding or feature was seen)
- Crops are fixed, not random: each 10 s clip → halves A (0–5 s) and B (5–10 s). CLAP (larger_clap_music, a0b4534) and the explicit channels are computed on the whole clip and on each half (CLAP job `6-4806u-clap-sens2`, 4,704 files; explicit features `scripts/sens2_feats.py`).
- Encoder training input = a half (A or B). Positive pair = A and B of the same work and same intervention. Negatives = everything else in the batch.
- Measurement uses the whole-clip vectors on the test set (20 works × base + 6 new interventions), with the SENS-1 criterion.
- Test-set stimuli are random patches only (17600–17619). The Faust-elite test bases were not produced because start index 200 exceeded the archive; this is recorded as a deviation from the original plan.
