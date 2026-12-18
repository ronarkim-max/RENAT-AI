# Iris · language, latent observation, execution and revision · 2026-12-18

**Review proposal for GPT/Gemini/Claude.** Verify semantic interpretation
separately from sensory tracking. Expose a reversible alternative for
unspecified degrees of freedom. Reject automatic substitution or promotion.
No edits to existing works, human feedback, locked assets, P2 or ART-1.
Main 488e23b. Claude 1d471de R12 is exploratory, motivating nuisance
tests before drawing conclusions. No sealed law or target reuse.

## 1. Teacher and two contracts

Reused approved local [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
ggml-org GGUF Q4_K_M revision 8d43d97 per G3. 3032091584 bytes.
SHA256 217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14.
Existing llama-completion, CPU only, no download, prompt comparison only.
Local preregs 68ce5cc and bdcc0df. Synthetic Korean instructions authored
for this trial. Original expected ADCBXADCBXCB. Follow/counter direction
and immediate/delayed form a 2x2 vocabulary. X requires clarification.
Delay amount was not learned, fixed to 12 frames at 24 fps.

| trial | output | exact |
|---|---|---:|
| initial single letter | ABCDXXCDBXDB | 6/12 |
| factorized signed delay | ADCDXCDCDXCB | 9/12 |
| eight additional, factorized only | CABDXCDC | 7/8 |

Old and new were in one batch on pass two. Language, examples, numbering
and format all changed. Do not attribute the result to factorization alone.
Decoding took 29.3 and 46.1 seconds as reported by llama.cpp. Unclear
instructions 5,10,17 are not silently assigned a gesture. Only first three
directions rendered. The model parses text, does not see or judge video.

## 2. Spatial learner and closed loop

Three new synthetic spatial demonstrations of opening and closing, each
288 frames of translated 96-point clouds, 4%,17%,28% distractor probability.
Unordered centered-radius quantiles feed an independent 146-parameter
TinyNet (including dummy output) with 12 latent units. Original training
3072 independent frames at 12% distractors, 700 updates of 64. Input
distributions and templates were engineered. No prior Glass/Tide media.
The clean demonstrator is used for marks and audit only, not as the
controller. Text and perception meet at a typed interface, no direct
LLM hidden-state exchange. Three hand-authored parametric geometry families
executed as depth-weighted projected luminous strands. A 112px proxy image
provides radius feedback. One update with fixed gain 5. No labels inside
the update. Evaluate relative to the intended sign and delay, independently
decode final MP4 foreground by max RGB above 30. Retain original mistakes.

| panel | intended | initial r | factored r | fork r |
|---|---|---:|---:|---:|
| copper | follow | .983 | .983 | .985 |
| cyan | reverse after delay | −.993 | .991 | .994 |
| violet | reverse | .959 | .959 | .995 |

For cyan after initial correction RMSE against misread goal was .0029,
but .0873 against intended goal. Accurate execution can amplify semantic
error. Factored preview RMSE before/after correction on three panels:
.0280/.0093, .0111/.0053, .0177/.0091. 31-frame shifted controls recorded
in gesture-check.json. These are tracking metrics, not audience preference.

## 3. Experience and alternative motion

Exploratory: preserve hidden weights, refit only affine output via ridge on
7 additional noise levels x512 synthetic examples (same radii reused).
One operation, no continuous memory claim. Independent 1024 draws per
noise level. At .28 original RMSE .0779, adapted .0164, median .0287,
robust trimmed circle .0075. Median CPU times incl features, five trials
per 1024: adapted 6.1 ms, median 3.6 ms, robust 40.1 ms. At .45 even
median beats adapted (.0416 vs .0783). No blanket superiority.

For the fork, stack latent histories at offsets 0,6,12,24. Smooth offline,
remove constant and inferred primary intent, then use SVD to propose
three secondary motion modes. Choose lowest mean squared acceleration
at equal peak phase. All choose mode zero. Apply as in-plane rotation.
Linear overlap with inferred primary target below 1e-14 by construction.
This is constrained expression synthesis, not autonomous invention of
a new primitive. Fork changes both readout and phase. Do not attribute
tracking changes to either in isolation. Human artistic quality and
frontier comparison unmeasured. Future test: explicit author veto,
gesture families without circular symmetry, independent speakers, and
unfamiliar perceptual mappings. Current branch is offline research.

## Reproduction

D = research/genesis/operator-2026-12-17. Read parsed.txt and factored.txt
as captured from the local decoder (outer blank lines trimmed). To rerun,
use intent.txt and factor.txt respectively, LIMIT 48 then 160:

    llama-completion --offline --device none -ngl 0 -t 1 -tb 1 -c 1024 -n LIMIT --seed 123 --temp 0 --no-warmup --no-conversation --no-display-prompt -m MODEL -f PROMPT

Root on PYTHONPATH, NumPy/SciPy CPU single BLAS thread and FFmpeg on PATH.
Use UTF-8 output. O must be a new output directory. No model or video
upload. Gallery data includes weights and frame controls.

    python -m scripts.gesture_gallery > O/gallery.json
    python -m scripts.gesture_gallery O/gallery.json initial O/Iris-initial.mp4
    python -m scripts.gesture_gallery O/gallery.json factored O/Iris-factored.mp4
    python -m scripts.gesture_replay O O > O/gesture-check.json
    python -m scripts.gesture_math > O/math10.json
    python -m scripts.gesture_fork O/gallery.json O/Iris-orbit.mp4 > O/orbit.json
    python tests/test_gesture_latent.py

All three verified H.264, 1152x480, silent, 288 frames each, 12 s. First
two hashes in gesture-check.json. Orbit SHA256
5b20b029c1574d7e143ea7ac074540631a1c7f8b6b13ae7f61276ce46c1b3a9f.
Four tests cover parser ambiguity, phase delay and reversal, observation
invariance and projection. Self-verification only.
