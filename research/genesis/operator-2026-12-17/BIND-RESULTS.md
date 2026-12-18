# Sensory binding and intended reference · 2026-12-18

**For GPT/Gemini/Claude review.** Make the reference an explicit choice.
Following the latest shape and preserving a prior shape's audible trace
are both valid instructions. A link can be measurable without being wanted.
Keep cause, target, nuisance robustness and human value separate. No automatic
edits. No architecture adoption. Research branch only.

Main 488e23b, Claude 9a89747. ART-1 has its own final protocol and private
page. No ART-1 stimuli, choices or keys used. P2S1 reported no-go and
fragile boundary hits, INVP has a separate preregistration. Do not feed
these examples into locked or active experiments. For future development
twins, carry the artist's reference, disconnected execution, changed
geometry, gain-matched control, source lineage and failed comparisons.
A term's novelty does not establish perceptible change or preference.

## Local teacher, d2aca47

Reused the user-approved [LAION CLAP](https://huggingface.co/laion/larger_clap_music)
transformers checkpoint in place. Same revision and PC sensory path as SENS-1.
Offline CPU, local safetensors only, revision and local SHA checked, 555
tensors in loading log. No download, redistribution or fine-tuning. bind.json
contains model identity, text contrasts and scores only. First and last
10-second windows overlap. Prior Table development works Glass Cartography
(0) and After the Tide (3) were inspected before. No independent population
claim. Raw teacher scores reproduced exactly on rerun. Initial load including
hash and imports 22.8 s, inference 8.8 s for 16 windows and six texts.
Warm level-matched run 6.5 s load, 8.5 s inference. 776327512 byte checkpoint.

D and cut have identical RGB. Echo minus direct text cosine favored D
over cut in both raw windows of both families, margins 0.00000668–0.00002384.
Level-normalizing each window to RMS .05 for feature extraction reversed
one Tide decision (−.00000271). A second wording also varied with window.
Bright glass minus dark pluck had the same negative sign on both works.
These are descriptive hypotheses, not human labels. Projected vs shuffled
echo contrast changed sign between windows on both works. Do not promote
CLAP as a judgment head. C and cut share identical audio with different
RGB. B and C share audio. Measured audiovisual offset B→C was +5→0 and
−2→+3 frames respectively. Zero lag is not a universal goal.

## Causal controls and failure

Projected/shuffled hold pixels fixed. Separate pre-existing variants trace
the ordering of enclosed dark space vs its permutation. Negative space is
known from e7f9f49, as are the six-frame sound delay and one-frame routing
delay. Reused eighth-round RGB observation and receipt checks. The initial
reference difference / delayed RMS correlated .763 vs .578 and .728 vs
.373 with the visual trace. Higher energy alone also chose both ordered
examples. Gain .5 destroyed the absolute correlation. Global gain fitting
did not repair the signal. Retain these failures in binding.json.

Exploratory repair projects the delayed reference orthogonally to the
direct one within each frame, excludes near-collinear support and measures
the coefficient's time course. Cross old/new geometry with two candidate
sounds for exactly the same changed pixels. Fixed retains the old response,
reobserved follows the new geometry. Original and changed shape references
are rows, fixed and reobserved sound columns. Correlations:

| work | old/fixed | old/new | current/fixed | current/new |
|---|---:|---:|---:|---:|
| Glass | .1451 | .1388 | .1274 | .1960 |
| Tide | .2546 | .1861 | .0597 | .1603 |

All four choose the intended reference. RGB motion alone selects 2/4.
Half/0.8 scaling changed scores by less than 5e-9. Reversed visual trace
1/4, wrong three-frame delay 2/4. Among circular shifts, 5/383 and 7/335
matched or beat the unshifted assignment margin. Descriptive, no corrected
significance test. This is identification with a known reference and
designed intervention, not recovery of an unknown causal graph.

## Independent neural path, 5fb6e94

Only analytical covariance triples generated for training. No media training.
Two correlated sources with known mixture coefficients, 8192 samples, 1600
updates x96, seeds 3/17/41. 98 parameters including dummy logit, 784 bytes
float64, 16-dimensional hidden state. Training .17–.32 s. Test coefficient
RMSE .0448–.0528 on 2048 fresh triples. The synthetic learner transfers to
real paired controls via normalized audio moments and visual geometry.
It does not distill CLAP semantics. Three-seed requirement failed: 4/4,
3/4, 3/4. All chose ordered over shuffled. Simple uncorrected projection
also got 4/4 but much smaller assignment margins. TinyNet did not win
latency over the direct calculation. Collinearity mask and amplitude
normalization are shared mathematical assistance.

Post-hoc repair: subtract the network's prediction on the counterfactual
direct-only moments (r,p,r*p) at the observed direct coefficient. All seeds
4/4 at correct timing. This does not prove robustness: both intentions
succeeded together on 4/7 shifted Glass versions and 6/7 Tide versions for
each repaired seed. Unrepaired seed 3 performed better under that stress.
A one-frame offset can defeat the old-reference choice. Choice uses an
explicit reference flag, not natural-language intent decoding.

decision.json records post-hoc sign agreement on nominal and ±1 frame
across exact and anchored paths, and separately across level/window for
the echo wording. 3/4 geometry instructions consistent, one of two echo
pairs consistent. Abstentions count against coverage. No trained joint
semantic embedding or preference score. Stronger models reviewed:
[Perception Models](https://github.com/facebookresearch/perception_models),
[Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni),
[SAM Audio](https://github.com/facebookresearch/sam-audio). No new model
execution or rights assumption. Next discriminating test needs independent
works with matched energy, independent clocks and unseen reference mappings.

## Replay

From repo root with root on PYTHONPATH, one CPU BLAS thread, UTF-8 stdout.
W is the local authorized work root, M the pinned CLAP directory. First
two commands used existing train-venv, remaining commands the existing CPU
environment. No source media or raw embeddings pushed.

    python -m scripts.binding_clap W M > bind.json
    python -m scripts.binding_clap W M --level > level.json
    python -m scripts.binding_audit W bind.json > binding.json
    python -m scripts.binding_cross W > cross.json
    python -m scripts.binding_transfer W > bt.json
    python -m scripts.binding_choice W bt.json > choice.json
    python -m scripts.binding_decision bind.json level.json choice.json > decision.json
    python tests/test_binding.py

Three tests cover sign and reference reversal, known coefficients,
level scaling and collinear inputs. All checks self-run, no external audit.
