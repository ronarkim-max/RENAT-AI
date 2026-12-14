# SENS-1 prereg: what does CLAP hear and what does it miss? (12-15 09:10, before measurement)
User directive §3: do not treat cosine similarity as artistic quality. First, **measure what the perceptual model (LAION-CLAP larger_clap_music, Apache-2.0, commit a0b4534, bin sha256 5c289311…) is sensitive to and what it is blind to**, then build the right fusion.

## Stimuli (actual Table renders, 10 s, 48 kHz stereo)
Base: 20 works = 10 random patches + 10 INV-1/INV-2 Faust elites. For each base, controlled variants (the same intervention for every base):
| Axis | Variant |
|---|---|
| Stereo | L/R decorrelation (wider) / summed to mono (narrower) — the spectrum stays the same |
| Micro-timbre | 1st-order lowpass ±1/3 octave; mild saturation (THD ~3%) |
| Time structure | time reversal; random reordering of 1 s segments; 2× tempo (resampled with pitch preserved) |
| Space | added reverb (zita, short) / dry |
| Dynamics | compression (flatter dynamics) / expansion |
| Degradation (reference) | +12 dB clipping, noise SNR 10 dB |
## Measurements
- Embedding distance d = 1 − cos for each variant against its base. Compare against the null distribution (base vs another base) and repeated renders (seed noise).
- **Sensitive:** the variant's d is significantly greater than 0 (sign test across the 20 bases, p < 0.05) **and** at least 10% of the different-work distance.
- **Blind:** otherwise. Expected: stereo is blind by construction (mono input), and time reversal may be partly blind (pooling).
- Text-axis probe (observation): changes in similarity to text such as "wide stereo" / "dry and close" / "evolving" / "harsh" / "warm" are recorded per variant. Interpreted only as hypotheses.
## Uses
- Blind axes get **explicit sensory channels** (stereo correlation and width, a modulation spectrum, segment-order-sensitive temporal features) in the fused representation.
- The perception representation of the CTAG-style concept-search experiment (SENS-2) = CLAP + these channels. It will be distilled into our own network later.
- The aesthetic verdict comes only from blind human listening, never from these numbers.
