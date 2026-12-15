# SENS-1 results: LAION-CLAP (music) is nearly blind to most expressive differences (12-15 09:30)
- Model: laion/larger_clap_music @ a0b4534 (Apache-2.0). bin sha256 5c289311… verified → `torch.load(weights_only=True)` → local safetensors (555 tensors). Git blob ids of every small file match the hub. 280 clips embedded in 90 s on the PC CPU (`clap_embed.py`).
- Stimuli: 20 actual Table renders (10 random patches + 10 Faust elites) × 13 controlled variants, 10 s, mono sum (CLAP input).
- Reference: median distance between **different works** 1 − cos = **0.037** (embeddings are concentrated in a narrow region to begin with).

| Variant (audio difference = RMS difference relative to the original) | CLAP median distance | Fraction of between-work distance | Verdict |
|---|---|---|---|
| +12 dB clipping | 0.0133 | **36%** | **Sensitive** |
| Saturation (audio difference about 100%) | 0.0035 | 9% | Weak (below the 10% bar) |
| Reverb (about 140–200%) | 0.0026 | 7% | Weak |
| Stereo decorrelation (after mono sum) | 0.0007 | 2% | Blind |
| Noise SNR 10 | 0.0004 | 1% | Blind |
| 2× tempo (about 100%) | 0.0002 | 0.6% | **Blind** |
| 1 s segment shuffle | 0.0001 | 0.2% | **Blind** |
| **Time reversal (about 110–140%)** | 0.00004 | 0.1% | **Blind** |
| Compression / expansion | ≈0 | ≈0% | Blind |
| ±1/3-octave brightness change | ≈0 | 0% | Blind |
| Mono (identical after mono sum, by construction) | 0 | — | Blind by construction |
- Statistics: every variant's distance is above 0 (Wilcoxon p < 1e-5), but **only clipping reaches 10% of the between-work distance**.
- Text-axis probes ("wide stereo", "played backwards", "evolving", ...): similarity changes are all < 0.001, so the probes are not informative.
- **Conclusions:**
  1. This CLAP is a **coarse genre/source-level** representation. It barely separates **time structure (reversal, order, tempo), space (reverb, stereo), dynamics, micro-timbre and noise** — the aesthetic differences a composer makes — and is nearly invariant to them.
  2. So **using CLAP cosine as quality or a reward is technically wrong** (empirical support for the user's warning). A CTAG-style search guided by CLAP will not tell apart time structure or space.
  3. Where it is useful: coarse source/genre identification. The RENAT sensory representation must **fuse it with explicit channels**:
     - an order-sensitive temporal representation (modulation spectrum + time-order statistics);
     - space (stereo correlation, early/late energy ratio);
     - dynamics (crest factor, envelope statistics);
     - micro-timbre (spectral fine structure, roughness, inharmonicity).
- **Next (SENS-2):**
  - A **RENAT perceptual encoder**: CLAP 512-d + explicit channels → trained to be sensitive to time, space, dynamics and timbre with a contrastive objective on Table-rendered variant pairs (the same interventions as data augmentation; distinguishing "same work, different expression"). Re-measure it on this battery.
  - Candidates to absorb that may see time structure better: MERT (non-commercial, evaluation only), BEATs, EAR_HEAR. Need separate approval.
