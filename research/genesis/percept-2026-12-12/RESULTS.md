# S-PERCEPT results (12-13 03:26–03:53 run, 36 synthetic clips, greedy, local)

| Condition | pitch | brightness | level | density | width | section | mean | median s/item |
|---|---|---|---|---|---|---|---|---|
| chance | .33 | .33 | .33 | .33 | .50 | .33 | .36 | |
| rule reading the digest numbers (computed before measuring) | .33* | .78 | .81 | .67 | 1.00 | .42* | .667 | 0 |
| 4B text (digest) | .47 | .61 | .89 | .75 | .64 | .42 | .630 | 2.3 |
| 9B text (digest) | .47 | .64 | .86 | .72 | .89 | .42 | .667 | 8.5 |
| 9B image (spectrogram + mid/side) | **.97** | .42 | .72 | .53 | .61 | .42 | .611 | 15.6 |
| 9B digest + image | .61 | .58 | .86 | .75 | .86 | .42 | .681 | 19.0 |

\* The digest carries no pitch or section information.

## Verdict (by the pre-registration)
- **Vision absorption rule (both pitch and section ≥ +0.15 and mean ≥ text): not met.**
  - Image alone took pitch from .47 to **.97** (+.50). Section stayed .42, the majority-class level, under every condition.
  - Mean: image .611 < text .667. Digest + image .681 ≥ text, but its pitch gain shrank to +.14.
- **Text perception problem:**
  - The 4B (.630) is **below** the simple rule (.667).
  - On axes the digest does carry, the models trail the rule on brightness (.61–.64 vs .78) and width (4B .64 vs 1.0). They do better on level and density.
  - So even with the same information, the 4B cannot read numbers into trends (consistent with F-029).
- **Separating information from capability:**
  1. **Information:** pitch is missing from the digest; a model that gets it from the image nearly solves it (.97). Most of the pitch difference is an information effect.
  2. **Capability:** 9B vs 4B on the same digest is +.04 mean. Only width shows a large difference (+.25).
  3. **Fusion failure:** given both inputs, the 9B lost pitch .97 → .61 and kept the digest-axis scores. The model does not integrate the two modalities per axis. That is a capability/representation limit.
  4. **Section (abrupt timbre change):** missed under every condition. Missing from the digest, and in the spectrogram the vanishing even harmonics are subtle; perception of it is unverified.
- **Cost:** image input is 7× slower than 4B text (15.6 vs 2.3 s per item).

## Decision
- **Harness (immediate, low cost):**
  - Measured trends go in as typed values: per-axis direction, change points, f0 tracking. Number reading moves from the model to code.
  - The rule baseline proved that this information is reliably computable from the digest.
  - The model's job is then not perception but **judging intent and causes** (separated in S-CAUSAL).
- **Neural (absorption):**
  - The vision path has strong pitch/spectral-structure perception but weak integration.
  - Next candidates are external encoders that hear audio directly: CLAP, MERT and audio-language models. Check rights first and compare with the same items.
  - Spectrogram reading is not the same as hearing; a direct audio encoder is more natural for time structure.

## Gemma-4-E4B direct hearing (12-13 18:35, addendum pre-registration)

| Condition | Pitch | Brightness | Level | Density | Width | Section | Mean |
|---|---|---|---|---|---|---|---|
| gemma text | 0.47 | 0.56 | 0.89 | 0.69 | 0.72 | 0.42 | 0.625 |
| **gemma audio (hears only)** | 0.33 | 0.39 | 0.14 | 0.25 | 0.36 | 0.42 | **0.315** |
| gemma audio+text | 0.44 | 0.67 | 0.89 | 0.69 | 0.72 | 0.42 | 0.639 |

- **Audio absorption rejected:**
  - Audio alone is at chance (≈ 0.33).
  - Pitch and section show no gain over text (−0.14 / 0).
  - Adding audio to text barely changes anything (+0.014).
- Interpretation:
  - Small omni models' audio encoders are tuned to speech and sound events. Over 30 s they do not perceive the slow trends of pitch, brightness and level in synthetic textures.
  - S-PERCEPT's "direct audio-hearing model" candidate is rejected at this scale.
- Next:
  - A trend extractor (a dedicated micro model or DSP) that produces typed trends to put into the digest.
  - In the WM-2 line, the world model's own audio-feature prediction takes over the perception role.
