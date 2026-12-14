# Sensory and aesthetic absorption candidates (12-15, sources checked; nothing installed beyond approvals)
| Candidate | Role | License / size | Status / use |
|---|---|---|---|
| LAION-CLAP `larger_clap_music` | Shared audio–text embedding (concepts, timbre, genre) | Apache-2.0, 776 MB bin (sha256 5c289311…), commit a0b4534. A safetensors conversion exists in HF refs/pr/1 (013f1d40…) | **Approved 12-15 08:30.** Official bin → weights_only load → local safetensors conversion. SENS-1 measures what it is sensitive and blind to |
| Audiobox Aesthetics | 4-axis production quality | CC-BY-4.0, on the PC | A1: catches distortion/noise/quantization; blind to muffling; cannot measure artistic interest → warning channel only |
| EAR_HEAR (ICASSP 2026 SongEval, 2nd place) | Multi-dimensional song aesthetics | Apache-2.0 | Candidate (song-focused; fit for experimental electronic music unverified). Needs separate approval |
| MERT-v1-95M | Self-supervised music representation (pitch, rhythm, timbre) | **CC-BY-NC-4.0** | Allowed for independent evaluation only; no distillation or transfer into commercial RENAT |
| MuQ, SongEval | Music representation / evaluation | Non-commercial | Same as above |
| CTAG (Creative Text-to-Audio via Synthesizer Programming) | Evolutionary search of a 78-parameter modular synth guided by CLAP | Paper / implementation | **Integration pattern to absorb:** Table Faust programs + CLAP + evolutionary search (the DIFF-1 result says CMA is the right choice). SENS-2 |
| AutoSynth (2026) | Editable synth programs from audio and text | Paper | Reference for the program-synthesis side |
| Instrumental (2026) | CMA-ES > GD for synth parameter matching; spectral initialization speeds it up | Paper | Consistent with DIFF-1 |
| DiffMoog | Wasserstein loss for frequency estimation | Open source | Candidate pitch-robust loss |
- Principles:
  - No single perceptual score is a reward. Measure blind spots first (SENS-1) and complement with explicit channels: stereo, temporal structure, modulation.
  - Only rights-clear (commercial-allowed) models feed internalization (distillation). Non-commercial ones are for independent evaluation only.
  - Aesthetic verdicts come from blind human listening; pluralism of taste is kept (no single preference model is fixed).
