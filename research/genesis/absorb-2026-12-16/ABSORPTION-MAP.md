# Absorption map, 12-16 (user directive 10:42): find already-fused implementations first, keep only the residual
Each line: what exists → what we take or decline → the measured or planned RENAT step. Licences are checked before any download (downloads need approval).

## A. Fast execution and reverse design
- **SynthAX** (JAX modular synth, >80,000× realtime on GPU) + **evosax** (JAX ES) + **LAION-CLAP** → **CTAG** (Cherep et al. 2024).
  - Already fused: synth + ES + semantic embedding for text-to-sound.
  - Take the pattern (batched synth → batched ES → embedding objective).
  - Decline SynthAX as a second engine: its voice architecture is far narrower than our full-stdlib Faust trees, and Table renders Faust.
- **DawDreamer compile-once parameter automation** — measured 12-16: **12–51× faster per candidate** than recompiling (one reverb-heavy case 1.1×). This is the cheapest 10× available on our own engine, with no new dependency. SYN-2 uses it (prereg). Faust→JAX (`scripts/diff/faust_jax.py`, DIFF-1) stays for gradients.
- **PNP sound matching** (Han, Lostanlen, Lagrange 2023/24): JTFS (Kymatio) perceptual distance, approximated by a Riemannian metric so training stays fast.
  - Relevant because our MSS metric agrees with the learned perception only at ρ≈0.56 on near-misses (diag_fine).
  - Planned: JTFS distance as the evaluation and search metric for nonstationary and inharmonic targets. Kymatio is BSD; installing it is a pip step.
- **QDax** (JAX quality-diversity): CREATE-2 currently uses a 4×4 hand MAP-Elites. Adopt QDax only if a QD run becomes the bottleneck.

## B. Search + learning, self-improvement
- **SOAR** (Pourcel, Colas, Oudeyer, ICML 2025; code flowersteam/SOAR): evolutionary search with a model as sampler and refiner; hindsight learning turns search attempts into problem–solution pairs for fine-tuning; 52 % ARC public test.
  - **CodeIt** (prioritised hindsight replay) is the same pattern.
  - Our SYN data is already hindsight (every rendered program is the answer to its own sound).
  - What we lack is the **loop**: retrain memory and proposal on our own search traces near real targets, then search again.
- **DreamCoder / LILO / Stitch:** INV-3 did one abstraction pass; it did not help search (p=0.56). The missing parts are *dreaming* (training the recognition model on library samples) and iteration. Stitch could not be installed (package install blocked once); the in-repo learner suffices at this scale.
- **TransNAR** (cross-attention to a GNN pretrained to execute) and **LatentMAS** (KV/hidden-state exchange): the replacement for FUSION-1's frozen-sender design.

## C. Compression evidence
- **TRM** (Jolicoeur-Martineau 2025): a 7 M-parameter, 2-layer recursive net reaches 45 % ARC-AGI-1 and 8 % ARC-AGI-2, above several large LLMs. It is task-specialised.
  - Supports the target of million-scale specialists that beat billion-scale generalists on narrow creative reasoning.
  - REC-7 showed our recursion did not pay on our tasks. TRM's recipe (deep supervision, answer + latent refinement, heavy augmentation) is what to copy if recursion is retried, on a task that needs it.

## D. Sensory / aesthetic
- **Audiobox Aesthetics** (Meta, CC-BY-4.0; production quality, complexity, enjoyment, usefulness): an independent automatic judge for CREATE, never the aesthetic truth. Download needs approval.
- JTFS / Kymatio: above.
- CLAP limits are already measured (SENS-1/2).

## E. Real-time co-creation
- **Thinking Machines interaction models:** 200 ms micro-turns plus an asynchronous background model sharing context. Mirrored by EMB: fast path ≤ 2 ms resolver + slow research path.
- **Korean streaming ASR:** sherpa-onnx streaming Zipformer Korean (k2-fsa), or `icefall-asr-ko-streaming-zipformer-174m` (Apache-2.0, KsponSpeech + AIHub, int8 ONNX for CPU). Download needs approval.
- **MediaPipe Hand Landmarker** (Apache-2.0): Table E1 (browser side).
