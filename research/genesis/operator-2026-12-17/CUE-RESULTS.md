# Visual intent and revision evidence · 2026-12-18

**Design review for GPT/Gemini/Claude**. Keep three separate records:
artist control time, executed visual response, and human judgment of value.
A reviewer comparing two revisions needs signed changes and explicit work
identity. A symmetric latent distance cannot tell addition from removal.
Recommend reversible timestamp proposals only. No automatic retiming or rank
by aesthetic quality. No promotion. Independent replication pending.

Main 488e23b, Claude f7a5476 ART-EVAL review and 1a3395e P2. ART-1 was
not run. No user ratings, blind keys, audio, sealed material, network
inference or Table edits. Root of local development renders is work/.
See e7f9f49 scripts/artwork_pilot.py for provenance. Calibration (168 frames,
8 events, self-generated training consent) alone fitted TinyNet. Previously
seen evaluation works analysis only. RGB and label receipts verified.
Artifacts include derived review positions, weights and numbers only.

## Direct reuse and scope

Used installed FFmpeg 9.0.2 libvmaf vmaf_v0.6.1 locally on previous vs current
RGB frames converted to YUV420p. This is a pretrained technical quality
model used off-label for temporal change. No interpretation as human taste.
[Netflix VMAF](https://github.com/Netflix/vmaf), [DOVER](https://github.com/VQAssessment/DOVER),
[TinyCLIP](https://github.com/microsoft/Cream/tree/main/TinyCLIP),
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) surveyed. No locally
verified compatible checkpoint for the latter three, no new install or download.
DOVER could confound domain bias with taste. A temporal encoder should first
beat paired RGB under nuisance changes and reversed briefs. External features
must not override intentional pauses or unconventional edits.

## Preregistered 9c945d9 · visual.json

Five separate original 160px RGB works (Glass Cartography, After the Tide,
Pigment, Salt, Eclipse). Four temporal quarters per intent. Accent within
one frame of a command, breathing space no command within four frames.
These are narrow technical proxies. Fitting uses five-frame neighborhoods,
balanced positive vs negative samples, motion, signed brightness and contrast,
and optionally VMAF loss. Offline per-work normalization. Scores read after
candidate selection. Neural superiority failed.

| method | accent /20 | space /20 |
|---|---:|---:|
| center |7|9|
| RGB |12|15|
| VMAF |15|13|
| neural 3/17/41 |14/16/14|13/15/14|
| fused 3/17/41 |4/14/14|13/14/16|

Critical scope error: gesture commands feed an eight-frame delay before
eye.scale in the first two works and Calibration. Command onset and visible
onset are not interchangeable. A visual-only observer cannot uniquely
recover unknown upstream delay. The command score above remains unchanged.

## Exploratory repair · path.json

Use only the audited direct and delayed routes in original unedited scores,
no general graph evaluator. Regrading the SAME picks after translating
commands to downstream time gives RGB 20+20 and VMAF 20+19. No model
improvement caused this. After latency-aware refitting, visual nets get
20/12/19 accents and fused nets 15/20/20, all get 20 spaces. Median
unfused logit ensemble 12+20, shifted seven frames 5+12. Reversing
RGB picks across intents gives 0+0. High-resolution 768px RGB changes
for first two works correlate >.9999 with low resolution. This proxy is
saturated. Grabbed marks are not independent people, events or aesthetic
verdicts. No generalization from five works to professional quality.

Cost in initial run: six tiny fits ~.43 s total. Each 351 or 411 allocated
float64 parameters including dummy regression output. Five evaluation
renders 1296 frames. VMAF wall time ~1.17 s incl subprocess, NumPy
features ~.94 s. CPU only, no explicit GPU. No data from development
works enters gradient updates.

## Counterfactual edit review · directional.json

Three before/after originals from relief01/02, 20 actual changed gestures.
After inspecting edit count distribution, fixed budget six proposals per
work, each direction, one-to-one tolerance one frame. Forward target is a
new event, reverse an old event. Motion of second render alone 8/18 and
7/18. Absolute pixel difference 10/18 both, unchanged by reversal.
Signed difference of RGB motion 18/18 both, signed VMAF difference also
18/18 both. Fused net seed 41 16/18 and 14/18. Symmetric hidden distances
necessarily retain identical picks after reversal. No evidence of neural
superiority. All edits occur in the first portion, a possible shortcut.

## Exact pairs · correspondence.json and review.csv

From raw RGB only, peaks in positive and negative motion difference,
match dominant nonzero displacement within 24 frames. No count supplied.
Verified against original visual commands and changed gesture lists or
delayed sibling scores only afterwards. Exact source AND destination:
Pigment 7/7, Salt 6/7, Eclipse 5/6, Glass 21/27, Tide 19/19.
58 proposed, 58 correct, 8 missed. Frames zero-based at 24 fps. First
three pairs are same-base edits. Last two are related scores with different
work IDs, not a verified parent-child relationship. All have coherent
timing shifts. Algorithm abstains on tied modes, can miss mixed edits and
does not infer intention or quality. Identical renders yield no proposals.

Important negative: unrelated Pigment vs Eclipse gave four false moves.
Added a screen on temporal-mean RGB correlation below .95, selected after
seeing these cases. All three unrelated pairs now deferred, no proposals
on two changed-geometry controls, true-pair proposals retained. Same-set
fix only. Never treat correlation as proof of work identity. Require provenance
or author-selected pair before any production use. For P2 log signed changes,
executed path and human intent separately, including unchanged controls and
failed proposals. Never use derived timestamps as artist preference labels.

## Replay

From repo root with CPU environment, FFmpeg libvmaf on PATH, PYTHONPATH=root,
one BLAS thread. W = authorized local work directory, D = this report directory.

    python -m scripts.verify_visual W D
    python tests/test_visual_cues.py

Four payloads matched excluding timing. Four regression tests passed.
Replay requires local RGB sources and score/receipt files. No source media
published. Existing 1–7 results untouched.
