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

## Additions 12-16 (before 14:00) (directives 2, 4 and 5 of 13:02)
- **Form homogenisation (CREATE-2: all 6 pieces chose "contrast").** The closest working systems are Jónsson, Erdem,
  Fasciani and Glette's sound Innovation Engines (arXiv 2606.09780, Jun 2026) and their study of automatic vs manual
  behaviour spaces for sonic QD (arXiv 2512.02783).
  - **What to absorb:** the form itself becomes a behaviour axis of a MAP-Elites archive, not a variable set per seed.
    Behaviour descriptors should be learned unsupervised from RENAT's own sensory digest (AURORA-style), not hand-named
    forms, so that new forms can be found rather than picked from a list. The concept/intent text conditions which cells
    are eligible; quality is RENAT's own critique plus listener answers.
  - Audiobox and JTFS stay as observation axes only.
  - **First experiment (CREATE-3, not yet pre-registered):** compare the number of distinct forms and listener
    preference at an equal render budget against the current piece2 pipeline.
- **Long-horizon structure:** MusicSwarm (arXiv 2509.11973) gets structure from interaction rules and shared memory, not
  fine-tuning. Libretto (arXiv 2606.22708) gives LLM agents an explicit structure representation. To be read for which
  part carries the gain before any absorption; neither is adopted yet.
- **Latent collaboration:** LatentMAS (Zou et al., ICML 2026; code Gen-Verse/LatentMAS) is training-free and passes
  last-layer hidden states and KV working memory between agents of the same model.
  - **Relevance to the FUSION-1 failure:** FUSION passed a learned latent from a different sender, and the receiver
    ignored it. LatentMAS avoids the translation problem by sharing the same model's own working memory.
  - **Cheapest probe:** Gemma-4 planner → Gemma-4 critic, sharing KV, vs a text hand-off on WM-3 edit tasks. It needs
    the PC runner, which is down (F-043).

## 12-16 14:40, directive 3 (14:01): structural residual reasoning instead of more search
- **Closest working method:** "Learning to Edit Visual Programs with Self-Supervision" (Ganeshan, Jones, Ritchie;
  arXiv 2406.02383).
  - An edit network takes the current program, the program's executed output and the target, and proposes one local
    edit (modify, add or remove a subtree). This is applied repeatedly inside a small search.
  - It is trained purely self-supervised: corrupt a program, then learn the edit that undoes the corruption, given both
    renders.
  - This is exactly "infer from the sensory residual which structure to add, remove or change". It needs no new labels:
    our `gen.py` neighbourhood groups (base + mutants) already supply corruption pairs.
- **Competitor and amortised end:** AutoSynth (Wu, Chin, Lin, Zhang, Xia; arXiv 2610.10774) generates whole editable
  Helm programs autoregressively from audio or text.
  - Trained on about 2 M rendered pairs, then GRPO with a mixed reward (CLAP, Basic Pitch, Audiobox CE/CU, spectral and
    MFCC).
  - It does no inference-time refinement, and editing is done by an external LLM. It beats DDSynth-RL and Synth
    Permutations in a 10-professional listening study.
  - **Lessons:** (a) amortised one-shot generation scales with rendered pairs, which we can produce cheaply
    (compile-once rendering); (b) a mixed perceptual reward rather than one metric is their answer to the MSS-vs-JTFS
    problem we measured.
  - Code is stated open (auto-synth.github.io); no weights or licence stated. To be checked before any use.
- **Learned mutation operators:** "Continuous Program Search" (Siper, Nasir, Khalifa, Soros, Azhang, Togelius; arXiv
  2602.07659) trains a flow-based mutation operator on logged mutation outcomes. Under an identical (μ+λ) ES it reports
  an order of magnitude fewer evaluations.
  - Our 4,471 SELF-1 traces were meant for this, but they are contaminated (see RESULTS-SELF1). They need to be
    regenerated first.
- **Perceptual metric:** Han, Lostanlen, Lagrange, "Learning to solve inverse problems for perceptual sound matching"
  (TASLP 2024), uses JTFS-based perceptual-neighbourhood (PNP) weighting.
- **SYN-4 plan (next pre-registration):** an edit network on the Faust DSL.
  - Input: m2's ProgEnc tokens of the current program, plus m2 AudEnc of its render, plus AudEnc of the target.
  - Output: edit operator × node.
  - Trained on corruption pairs from the neighbourhood generator; inference is a beam over proposed edits, each
    verified by a render.
  - Compared at an equal render budget against RC and random structural mutation (RCS), and judged by both MSS and
    JTFS, so that a gain on one metric alone does not count.

## 12-16 ~15:52: creative-language grounding (directive 15:41 §3). EMB is not continued with embedding variants
- **Measured failure (EMB-G):** a frozen LM's text space does not carry what a word does to a work.
  - 먹먹하게 → darker is grounded in a sensory change, not in co-occurrence.
  - The few-shot read-out (job 7-0007, 87 phrases × 11 passes of ~600 tokens on a CPU-offloaded Gemma) runs past its
    90 min limit. It is abandoned for cost, and that layer/read-out line is closed per the directive.
- **Human grounding data that already exists (word → measured transformation):**
  - SocialFX (Zheng, Seetharaman, Pardo): 4,297 terms from 1,233 people, mapped to EQ, reverb and compression
    settings, listened before and after.
  - SAFE (De Man et al.) and Audealize (Interactive Audio Lab): Audealize includes an API with crowd-sourced
    word→EQ/reverb maps.
  - Analyses show words cluster into general vs effect-specific terms, with strong feature–descriptor correlations.
- **Open-vocabulary bridge already built:** Text2FX (arXiv 2409.18847) optimises effect parameters through CLAP
  text–audio similarity, without a closed vocabulary.
  - A 2025 study (arXiv 2510.14249) tests whether CLAP-type embeddings encode SocialFX timbre semantics.
- **What RENAT needs beyond these:** meaning that depends on the work and the intent, plus Korean and other languages,
  and the same grounding for motion, light, form and laws, not just audio effects.
- **Direction:** learn concept meaning as an operator, i.e. the change it causes in RENAT's own sensory and behaviour
  descriptors, across media. This uses the human word→transformation data where licensed, the law domain's behaviour
  categories, and the user's own corrections in Table sessions.
  - Language enters through a multilingual encoder only as an index into these grounded operators, not as the meaning
    itself.
  - First step: check the SocialFX, SAFE and Audealize licences and data availability. Nothing has been downloaded;
    each download needs approval.

## 12-16 16:05: latent exchange between networks — the external causal audits answer our question (no probe run needed)
- **"When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs"** (arXiv 2608.04893)
  used deranged, zeroed, random and no-private controls on Qwen3-4B/8B/14B, Mistral-Nemo and phi-4:
  - Same-model relay (LatentMAS-style) transfers example-specific content **only when the receiver needs information
    only the sender has**. In a private-registry task, the true relay beat a deranged one by about 75 points.
  - On GSM8K, ARC and MedQA the pairing effect stays within ±2.8 points. Large "gains" from the channel there are
    generic sender computation, not content.
  - C2C (learned cross-model projector) showed no detectable example-specific transfer. KVComm showed partial transfer,
    about a tenth of the ceiling.
  - Their rule: require a mismatched-cache control before crediting a channel.
- **Related:**
  - Zhang & Emu, "Do latent channels actually communicate?" (arXiv 2607.26773).
  - A negative result on cross-model activation transfer (arXiv 2606.03280).
  - "Close Enough is Nowhere Near" (arXiv 2610.22016), whose C2C projection ablation collapses.
  - Working heterogeneous methods to compare before building anything: Dery et al. KV alignment (arXiv 2601.06123),
    Latent Cache Flow (arXiv 2605.22863), dense heterogeneous alignment (arXiv 2606.13594), XKV dual-cache
    (arXiv 2608.20617), and a closed-form linear KV map within model families (arXiv 2608.03893).
- **What this means for RENAT:**
  - It explains FUSION-1 without new compute. The sender held little that the receiver lacked: the probe showed type
    plus latent at about 0.45, roughly the type alone.
  - Latent exchange is worth building only where there is real **information asymmetry**: for example, a sensory or
    execution network that has seen the render, or the law's simulation, that the language model has not.
  - The planned "Gemma planner → Gemma critic, shared KV" probe is dropped: it is a same-model, no-asymmetry setting
    that the audit already measured.
  - The next fusion test, when built, is the observation → policy channel. LED-1's policy reads the oracle and
    simulation observation, which the LLM never sees; it would be tested with the audit's deranged and zeroed controls.

## 12-16 18:45: execution-aware learned search and inverse design (directive 18:25 §1). What to absorb, not re-derive
- **Internal (another RENAT session, already in this repository):** the Table session's `genesis/compose.py`.
  - A forward model that uses **execution-derived linearisation**: rest state, Jacobian eigenvalues and output
    sensitivities at three input levels. It lifts gain/step prediction from about 0.49/0.53 to 0.62/0.64, which is
    exactly what LED-3's static features could not do.
  - **Composition of verified parts** as the generator.
  - Their handoff of 10,000 rows (run facts, linearisation, replay-verified) is now the shared data.
- **CrossBeam** (Shi, Dai, Ellis, Sutton, ICLR 2022) and its follow-up **LambdaBeam** (2023): a neural policy chooses
  how to **combine already-explored programs** into new ones, conditioned on search history and **partial program
  executions**, trained on-policy from its own searches.
  - This is the direct template for the next step after INV-4: condition the composer on the executed results of the
    compositions tried so far.
- **ODEFormer** (d'Ascoli, Becker, Mathis, Schwaller, Kilbertus, ICLR 2024): a pretrained transformer that maps one
  observed trajectory to a symbolic multi-dimensional ODE. Code, model and benchmark are public (pip `odeformer`).
  - A ready-made inverse map from **behaviour (trajectory) to law**, usable as an independent proposer once the
    licence is checked.
  - Its grammar differs from RENAT's bounded form, so it would serve as a proposer whose output is projected into the
    RENAT grammar, not as a replacement.
- **Order:** INV-4 (amortised wish → composition, own network) → INV-5 (CrossBeam-style conditioning on executions in
  the search) → ODEFormer as a cross-check proposer after a licence check.

## 12-16 21:05: CREATE quality bottleneck, external candidate (not downloaded; approval needed)
- **Listening page 3:** every CREATE-3 piece was rated poor (quality 1.6/5). CREATE-4 tries classical synthesis and
  arrangement practice first. The strongest legal external route is a music foundation model.
- **ACE-Step 1.5** (ACE Studio + StepFun):
  - Code and weights are MIT-licensed according to the HF model cards and GitHub. v1-3.5B is Apache-2.0.
  - The README recommends the "2B turbo" DiT for GPUs with **≤ 6 GB** of VRAM, so it fits the GTX 1660 SUPER (6 GB)
    in principle. Speed on that card is unmeasured.
  - It offers LoRA personalisation, repaint, cover and extract (stem) modes, and reports quality-scoring tools.
- **Still to check before any use:**
  - training-data provenance and any usage restrictions beyond MIT;
  - exact file sizes and hashes;
  - whether it runs offline on Turing (fp16, no bf16);
  - rights of generated outputs.
- **Intended use, if approved:**
  1. A blind quality reference for listening page 4, so the bar is measured.
  2. A teacher for RENAT's own material and arrangement networks (distillation of features or latents). It would not
     be a permanent route for the work itself.
- Nothing has been downloaded.

## 12-16 22:06: the 22:02 directive (absorb creative intelligence itself), first map and concrete next experiments
Facts below are from the cited primary pages (fetched 22:03–22:06). Nothing beyond ACE-Step has been downloaded.

### Music (directive §2, §6)
- **ACE-Step 1.5** (arXiv 2602.00744; MIT).
  - **The split it learned:** an LM (Qwen3-based, 0.6–4B) acts as a "composer agent". It writes a structured song
    blueprint (metadata, duration, lyrics, captions, chain-of-thought) and 5 Hz semantic tokens. A DiT (2B, VAE
    latent) is the acoustic renderer.
  - Distillation takes the DiT from 50 to 4–8 steps.
  - The data, as described: 27 M tracks annotated, filtered by reward models.
  - **What RENAT can absorb:**
    - (a) **the blueprint level:** form and arrangement plans are explicit and editable, which matches RENAT's Act/form
      layer;
    - (b) **DiT conditioning on reference audio and repaint/extract:** a teacher for timbre and production;
    - (c) **its latents as a perceptual target:** align RENAT's sound space to the ACE VAE or DiT features.
  - The approved scope is evaluation only; distillation will be decided separately.
- **Symbolic music models** (editable structure; a path to "reverse-design into an editable form"):
  - EleutherAI **Aria** (code Apache-2.0; 1B LLaMA-3.2 arch; about 60 k h of piano transcriptions; weights licence to
    check);
  - **MIDI-LLM** (Llama-3.2 Community licence; AMT tokens);
  - **Anticipatory Music Transformer** (Apache-2.0 tokenisation);
  - **MIDI-RWKV** (infilling);
  - **YuE2** (weights CC BY-NC: evaluation only).
- **Reverse design of audio into editable structure:** stem separation plus transcription (for example Demucs, MIT;
  Basic Pitch, Apache-2.0; licences to verify). ACE output → stems → notes → RENAT instruments and Act graph.
  - This turns a teacher's finished audio into RENAT-editable structure, and makes it measurable how much of the
    teacher's quality survives in RENAT's own rendering.

### Cross-media transfer (directive §3; VIS-INV-1 B failed)
- **Relational bottleneck / Abstractor** (Webb et al., Altabaa et al.): feed downstream reasoning only relations,
  which gives faster learning and systematic generalisation of relational patterns. This fits RENAT exactly: what
  should transfer is "periodic / regular / contrast / symmetry" as relations, not media features.
- **Learning analogies by contrasting abstract relational structure** (LABC, Hill et al. 2019): the training scheme is
  the key that makes abstract relations transfer to unfamiliar target domains.
- **Planned test, VIS-INV-2:**
  - Both media expose the *same relation tokens* (for example regularity, contrast, symmetry or stability, each
    computed from the medium's own measurements). They share a relational trunk, with medium-specific part encoders
    and decoders.
  - Train on law plus visual with some relation-value combinations withheld in one medium, and test whether the other
    medium's experience fills them.

### Latent communication (directive §5)
- **Cache-to-Cache** (ICLR 2026; github thu-nics/C2C, licence to check): fuse a sharer's KV cache into a receiver.
  Reported +3–5 points over text and about 2× lower latency.
- **Latent Cache Flow** (arXiv 2605.22863, CC BY 4.0 paper): compressed cache transfer across differing contexts.
- **vec2vec** (NeurIPS 2025): unsupervised translation between embedding spaces (the strong Platonic representation
  hypothesis). This is a route to translating the receiver's own space without paired data.
- **Implication for LAT-1:** LAT-1a's failure was a fitting set limited to two phrasings (an adapter on frozen
  read-outs). C2C-style *trained fusion inside the receiver* is the next fair test. RENAT's receiver is small, so the
  fusion adapter can be co-trained.

### Program synthesis / law inverse design (directive §4)
- **Execution-guided neural program synthesis** (ExeDec, LambdaBeam/AbstractBeam): decompose in *execution space*,
  so the network predicts intermediate behaviours rather than whole programs. This outperforms test-time fine-tuning
  on compositional generalisation in ARC (Ouellette 2025).
- **Library learning** (DreamCoder, LILO with Stitch compression): RENAT's 1,061 parts are a fixed library; learned
  abstractions from solved wishes are the missing loop.
- **Planned test, INV-9 (execution-guided):** the network proposes the *first part* and observes its simulated
  behaviour, then proposes the second conditioned on that behaviour (two-step execution decomposition). Tested on
  unseen combinations, where INV-4/6 stalled.
- **Rule kept:** a gain from Table's verifier or from search alone is not counted as network intelligence. INV-8
  (RENAT's own forward model) and INV-9 are network-side.

### Other media (directive §1): first candidates; licences to verify on each official page before any request
- **Physics / world models (abstract dynamics):**
  - **V-JEPA 2** (Meta; GitHub facebookresearch/vjepa2, reported mostly MIT; 1.2 B parameters): it predicts
    representation changes, not pixels.
  - **jepa-wms** (DINO-WM and V-JEPA-2-AC world models).
  - The fit for RENAT: a learned latent of *how things change*, the same quantity the law medium measures. It is a
    candidate shared relation space across law, visual and motion.
  - Its ViT-G is too large for 6 GB except offloaded; the small encoders are feasible.
- **Visual encoders:**
  - DINOv3 has its own licence (the "DINOv3 License"; not OSI). Read it before any use.
  - DINOv2 ViT-S (Apache-2.0 upstream) is the small, fast option for a visual perception space.
- **Video:** Wan 2.2 (Apache-2.0; the 5 B model is the one in reach); LTX-2.5 (permissive per the vendor).
  - Recorded caution: a blog post (Towards AI, 2026) reports that the "Wan 3.0 open weights" pages are false. Verify
    every claimed release on the official repository.
- **Music, besides ACE-Step:** YuE2 (weights CC BY-NC: evaluation only); MiniMax Music 3.0 (open weights reported
  2026-08; licence and size to verify, about 11 B parameters, not in reach locally).
- **Selection rule:** RENAT absorbs representations and skills into its own networks (distillation into ≤ 100 M
  parameter students, alignment to shared relation tokens). It does not route work to these models permanently.
  Downloads beyond ACE-Step need a separate approval, item by item.
