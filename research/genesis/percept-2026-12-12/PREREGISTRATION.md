# S-PERCEPT pre-registration: does an absorbed model perceive the temporal structure of sound? (12-12 18:45, before measurement)

**Why:**
- In A2 the 4B critic misread the sensory digest (called −14.67 LUFS "very quiet") and could not connect observation to cause to edit (F-029).
- Audiobox only flags distortion and noise (A1).
- Before the critic or learning, we measure whether the perception layer itself works. The candidates come from outside: Qwen3.5-9B text and vision (mmproj).

**Items:** `scripts/percept_build.py var/percept 36 7`, 36 synthetic clips of 30 s each.
- Pitch, brightness, level and event density each rise, fall or stay flat, independently.
- Stereo width is narrow or wide; abrupt timbre change at none / ~10 s / ~20 s.
- The ground truth is the synthesis parameters (`TRUTH.json`), never sent to the model. Unrelated to locked evaluations; no external transfer.

**Conditions:**
- 4B-text, 9B-text, 9B-image, 9B-both.
- Optional: Claude-text, sending only synthetic, non-locked material; subscription CLI.

**Reference baselines (computed before measuring):**
- Chance: about 0.33 per axis (width 0.5).
- A rule baseline that reads trends straight from the digest numbers: mean 0.667. Per axis: brightness .78, level .81, density .67, width 1.0, pitch .33 (no pitch in the digest), section .42.

**Scoring and verdict (fixed in advance):**
- Accuracy per axis and mean; n = 36, greedy.
- The digest has no pitch or section information, so text conditions cannot be judged on those two axes. Vision can see them in the spectrogram.
- **Vision absorption adopted** if 9B-image or 9B-both is ≥ 0.15 above 9B-text on pitch and section, and its mean is ≥ 9B-text. It then joins the A2 critic input (spectrogram image + digest).
- **Text perception problem** if a text model's mean is below the rule baseline (0.667). That means the model reads numbers worse than a simple rule.
  - Next step: put typed trend summaries in the digest itself (a harness), or measure whether training is needed.
- If neither holds, record it and consider an external audio-understanding model that hears audio directly (audio-language models) as the next absorption candidate.

## Separating input information from capability (added 12-12 22:50, before measurement; user directive)
- **Information available in an input:** the rule baseline reading the same digest (0.667) and the per-axis availability (the digest has no pitch or section).
  - Gains or losses on an axis the input cannot carry are not a capability gap; they are an information gap.
- **Neural capability:**
  1. Same input, different model (4B-text vs 9B-text).
  2. Model vs rule on the same input. A model below the rule means a number-reading or reasoning capability gap.
- **Vision gain:** 9B-image/both minus 9B-text. On axes the digest can carry (level, brightness, density, width), a gain is a capability or representation effect. On pitch and section, it is mostly an information effect. The two are reported separately.
- Jobs: 3990–3999 (after the runner restarts and loads the approved allowlist).

## Addendum: direct audio hearing (12-13 18:10, before measurement; HF download approved 12-13 17:24)
- Model: Gemma-4-E4B-it Q4_0 + mmproj Q8_0 (Apache-2.0, audio and vision). Conditions: text, audio, audio+text (same 36 items, greedy).
- **Audio absorption adopted:** gemma-audio is ≥ 0.15 above gemma-text on pitch and section, and its mean is ≥ the rule baseline 0.667. It then becomes the A2/WM critic's perception input.
- Otherwise: input-information vs capability is recorded per axis.
