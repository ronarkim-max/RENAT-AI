# Grain / Estuary · cross-material transfer · 2026-12-18

**Design review**. Preserve transferable towers and fit a small relation
from demonstrations, with direct feature fitting retained as a baseline.
Do not promote this design or equate assignment accuracy with art quality.
Main 488e23b, Claude ad19137 PORTFOLIO-REVIEW, Codex pc-av-1212 f843ee0.
This is the independent codex/neural-operator-1217 line (rounds 1–10 here
and in the sibling operator directory). No P2 continuation, ARR generation,
blind ratings, locked data or changes to other branches. Prior work's linear
ties and weak material transfer motivated the matched controls.

## Teacher, networks and ablations

Prereg d543540. Direct reuse of approved [LAION-CLAP](https://github.com/LAION-AI/CLAP)
local checkpoint pinned in binding_clap.py. Extracted 1024-dimensional pooled
audio state and its 512-dimensional projection in one forward pass. First
projection agrees with get_audio_features. No new installs or external data.
Other reviewed implementations [ImageBind](https://github.com/facebookresearch/ImageBind)
(CC BY-NC 4.0 release) and [OpenCLIP](https://github.com/mlfoundations/open_clip)
were not loaded. Used the existing Genesis TinyNet and Adam and adapted
pc-av's two-tower gradients to symmetric cross-example contrast instead of
time alignment. No old artwork, no musical material.

Aperiodic filtered friction noise and anisotropic print fields have independent
noise seeds. Two hidden continuous factors couple spectral rolloff and
fluctuation depth to spatial texture. No target factors enter encoders.
A shared generative recipe is a strong prior. No evidence of innate
correspondence or recognition of real-world materials. 80 training pairs,
24 new, 24 new with carrier and contrast shift. Unit-normalized six-component
messages. 350 full-batch updates, seeds 3/17/41. Rank one of 24, ties count
against the model. Candidate order permutation verified in follow-up.

| audio source | pair parameters | same hits | shifted hits | ridge same / shift |
|---|---:|---|---|---|
| explicit 16 |1116|16/12/15|12/13/17|17 / 12|
| CLAP pooled |25308|4/5/2|4/4/5|7 / 7|
| CLAP projected |13020|4/2/4|2/2/3|4 / 3|

Linear contrastive control with same loss/steps on explicit features:
17/15/16 and 16/12/20. **Primary failed.** CLAP extraction on one CPU
thread 147.73 s plus 26.54 s startup including verification, under variable
host load. Explicit pair fit .17–.22 s after extraction. No learned teacher
distillation claim. CLAP vectors stay local. This task rewards specific
low-level detail, not general semantics.

## Exploratory transfer

Fresh 40 shifted examples, 4/8/16 paired supports, last 24 queries. No
mapping ID supplied. New mappings rotate axes, multiply and sum, or apply
a nonlinear warp. Fitting an affine map between latent spaces helped for
rotation (seed 3: frozen 0 to 14/24 with 16 supports), but explicit
regression got 17. Nonlinear mappings remained difficult. See relay.json.

Separate 24 supports and 24 queries in library.json. Reused round-six
leave-one-out selection over kernels per output dimension. Three frozen
towers per side, 18 values per side. Fourth rule is a seeded random
two-layer function. No artist metadata or query labels for fitting.
All rows share query sounds, not 96 independent works.

| relation | raw adaptive | latent affine | latent adaptive | raw + latent adaptive |
|---|---:|---:|---:|---:|
| rotation |13|10|18|13|
| product and sum |11|9|12|10|
| nonlinear warp |9|5|9|7|
| random neural field |11|7|7|10|

Latent adaptive 46 vs raw adaptive 44, 19 wins / 17 losses. Do not infer
neural superiority. Permuted demonstration pairs reduce 46 to 4. Receiver
channel permutation reduces 46 to 3. Loss of correspondence alone does
not establish semantic reasoning. Weight-only int8 restores 46, quantizing
both weights and messages restores 45. Three pairs: 3348 active parameters
and 24 float64 scales = 3540 packed bytes before metadata, 18 signed bytes
per quantized message. Excludes normalization, support memory, feature
extraction, kernel inverses and rendering. Quantized values were converted
back to float for computation. No int8 speed claim.

## Executed artwork and limits

Grain-Estuary.mp4, 960x540, 240 frames at 24 fps, ten seconds. Noise effect
from first additional query, no music. Each of the four learned relations
retrieves one print plate for the same noise. Actual latent picks 0,19,0,0
in four distinct galleries. Correct index 0 in each. Second-layer mismatch
retained. These indices select the pigments' spatial grain and ridgeline
structure. Motion also depends on an explicit noise envelope. Palette,
landscape, composition and renderer are authored. This is a visual study,
not self-originated artistic intent. No quality verdict. Full decode passed.
Local SHA256 6560f18963dafdc2ca1d5bc59c24f87718c786005122a88c0d4b9087a64b4fb9.

## Replay

Root on PYTHONPATH, single BLAS thread. M = existing pinned CLAP directory,
O = fresh local output directory. First command uses existing PC train-venv,
rest use CPU environment. UTF-8 stdout. No network. No teacher cache required
to render from archived library.json. Do not publish the feature cache.

    python -m scripts.grain_source M O/grain.npz
    python -m scripts.grain_bridge O/grain.npz > O/bridge.json
    python -m scripts.grain_relay O/grain.npz O/bridge.json > O/relay.json
    python -m scripts.grain_library O/grain.npz O/bridge.json > O/library.json
    python -m scripts.grain_check O > O/graincheck.json
    python -m scripts.grain_scene O/library.json O/Grain-Estuary.mp4
    python tests/test_grain_bridge.py

Four tests cover gradients in both towers, unseen-label isolation, tie
handling and quantization. Self-check only. Next independent test needs
real creator-supplied paired examples with deliberately conflicting
low-level cues. Keep artistic preference and technical correspondence separate.
