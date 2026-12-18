# ABSORPTION MAP 2 (12-17, after REV-1–4)

Every link was checked on 12-17. Rights are as stated on each official page. "Eval" means local offline evaluation
only, and needs its own approval.

## What REV-1–4 established (and why it changes the target)
- Separation and transcription recover only a skeleton.
- The identity of a piece lives in the **production and arrangement layer**: drum pattern, timbre automation, mix,
  effects, layering over time.
- RENAT's renderer cannot reach external timbres. So absorbing external *analysers* gives diminishing returns, and the
  value is in absorbing external **generative structure knowledge** that RENAT's own network learns and recombines.

## A. Music: arrangement, texture, form (generative structure)
| candidate | what to take | rights | fit |
|---|---|---|---|
| Anticipatory Music Transformer (Stanford CRFM, `stanford-crfm/music-medium-800k`, 1.44 GB) | infilling and accompaniment conditioned on other tracks; anticipation as a mechanism for planning toward future events | code Apache-2.0, weights apache-2.0 (HF card); trained on Lakh MIDI | **high**: multi-track arrangement knowledge; small enough for 6 GB |
| MIDI-RWKV (SFU Metacreation) | long-context multi-track infilling on a linear-time RWKV-7; **state tuning** (personalising by tuning only the recurrent state) | code MIT; weights in repo, licence unstated; GigaMIDI training data is CC BY-NC | high as a *method* (state tuning = extreme-light adaptation); weights need a rights check |
| Moonbeam (QMUL) | MIDI foundation model with absolute plus relative attributes | open code and weights (licence to check) | medium |
| Midi-LLM (MIT, Llama-3.2-1B base) | text → multi-track MIDI | licence to check (Llama base licence) | low (heavy, LLM licence) |
| MusicGen-Stem / Stemphonic / MGE-LDM / Multi-Track MusicLDM | joint stem generation, arrangement imputation | mostly papers; weights vary | design reference: stems as parallel channels of one distribution |
| PDMX dataset | 254k multitrack MusicXML, **CC-0 / public domain** | CC-0 / CC-BY package | **highest-rights training data** for an own arrangement model |
| Lakh MIDI / LPD | 174k multitrack MIDI / pianorolls | CC-BY 4.0, but contains copyrighted works (documented) | evaluation only, or after rights review |
| MuScriptor (Kyutai) | real-mix multi-instrument transcription, onset F1 60.4 vs 32.5 | code MIT; weights **CC BY-NC 4.0, gated** (license acceptance + HF login) | eval only; needs the user to accept the gate; RENAT never handles credentials |
| allin1 | beats, downbeats, sections, **frame embeddings** | MIT (absorbed 12-17, REV-3) | done; next: use its 24-d frame embeddings as a structure channel |
| MuQ / MERT / OMAR-RQ | music SSL representations (structure, texture) | MuQ code and checkpoints open (licence to check); OMAR-RQ open | a texture and structure descriptor for critique |

## B. Other media (to keep the effort balanced, not music-only)
| medium | candidate | what to take | rights |
|---|---|---|---|
| artificial life | ASAL (Sakana/MIT) and ASAL++ (UCL) | foundation-model-scored search over Lenia, Boids, Particle Life, NCA: target, open-endedness, illumination | ASAL++ code public (licence to check); ASAL thesis CC BY 4.0 |
| 3D | TemplatePrograms (Jones et al.), PyTorchGeoNodes, NNProc | infer *generative template programs* from examples; differentiable shape programs; invertible procedural models | code released (licences to check) |
| motion graphics / video | Motion vectorization (Roblox / Columbia), MG-Gen | video → editable SVG motion program; image → layered animation script | paper and code (licences to check) |
| abstraction | DreamCoder → Stitch → LILO → ReGAL → AbstractBeam | library learning: compress solved programs into reusable abstractions, shared across domains | mostly MIT or open |

## C. The fusion design (not a list)
One loop, shared across media; each medium keeps its own executor:
1. **Executor per medium.** Music: Faust/music4. 3D: shape programs. ALife: Lenia/NCA. Motion: SVG motion
   programs. Each is a program space RENAT can run.
2. **Inverse model per medium.** External absorbed analysers (allin1, Demucs, transcribers, motion vectorisation,
   template-program inference) map works into program traces.
3. **Shared abstraction library.** DreamCoder/Stitch-style compression over the traces of *all* media. An
   abstraction enters the shared library only if it compresses traces in ≥ 2 media. This is the rule already found in
   VIS-INV-7/9: only shared operators (pass-through) transfer, combining ones do not, so nothing is forced into one
   space.
4. **Generative prior per medium.** An absorbed open model (e.g. the Anticipatory Music Transformer) proposes
   structure. RENAT's own small network learns to propose *abstractions* (from 3) and is tested on transfer to
   unseen works.
5. **Critique.** Intent declared before generation (CREATE rule); SSL descriptors (MuQ, allin1 embeddings) plus
   listening.

## D. Three separate tests (12-17 directive)
- **Reconstruction:** a work → program → re-render; identification plus component accuracy against known truth (as
  in REV-3).
- **Transfer:** abstractions learned from set A are used on new works B (held out). Does their description length
  drop?
- **Originality:**
  - Do generated works occupy descriptor regions absent from both the training works and RENAT's earlier output
    (novelty against memory)?
  - And does a listener rate them, intent-relative?
  - High identification is never evidence here.

## E. Requests (each needs explicit approval)
1. Anticipatory Music Transformer weights (apache-2.0, 1.44 GB, HF revision 93b6eb7e…): local offline evaluation,
   and as a teacher for arrangement *infilling* experiments. Distillation stays a separate decision.
2. PDMX (CC-0 / public domain MusicXML): download, for training RENAT's own small arrangement and texture model. The
   cleanest rights of any multitrack corpus.
3. MuScriptor small/medium (CC BY-NC, gated): evaluation only. It requires the user to accept the gate on HF
   themselves.
4. ASAL++ code and a pinned ASAL-equivalent: an ALife search experiment, to keep the media balanced.

## F. 12-17 (late): LLM program search, test-time hindsight and cross-media program writing (for INT-3)
Checked 12-17 from the official pages. Nothing was downloaded. "Take" means method or code to adapt inside the INT
kernels; no new dependency is planned.

| work (date) | public code, licence | take / decline for RENAT | expected effect on the measured bottleneck | T4 cost |
|---|---|---|---|---|
| [SOAR](https://arxiv.org/abs/2507.14172) (07-2025; [code](https://github.com/flowersteam/SOAR) MIT) | test-time iterations: select by execution, hindsight-relabel, re-fine-tune the sampler. Qwen-2.5-Coder-7B SOAR-6k 36.25 % vs Sample&Refine 14.25 % on ARC-test; test-time iterations alone about +5 % | **take** the test-time step (INT-3). Our hindsight is exact (simulator labels) | E1 A 0.229 on unseen combos: the only lever that learns from the unseen targets themselves | 2–3 T4-h (estimate) |
| [TTT for few-shot](https://arxiv.org/abs/2411.07279) (11-2024) | temporary LoRA updates at inference; up to 6× fine-tuned baselines on ARC (8B) | take: per-world LoRA, discarded afterwards | as SOAR | in INT-3 |
| [ThetaEvolve](https://arxiv.org/abs/2511.23473) (11-2025; [code](https://github.com/ypwang61/ThetaEvolve), licence not stated) | test-time RL inside an AlphaEvolve-style loop, 8B open model, new bounds on 2 AlphaEvolve problems; lazy penalties against stagnation | take the claim and the lazy-penalty idea; **decline** RL at 8B (too heavy for T4) | supports test-time learning over inference-only | – |
| [ShinkaEvolve](https://arxiv.org/abs/2509.19349) (09-2025, ICLR 2026; [code](https://github.com/SakanaAI/ShinkaEvolve) Apache-2.0) | parent sampling, code-novelty rejection, bandit over LLMs; SOTA circle packing in 150 samples | take **novelty rejection** (XMED-1 duplicated genomes: 2,020/3,000 unique) as a cheap filter in later INT search; decline the framework (API/agent-oriented) | fewer wasted executions per budget | negligible |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) (Apache-2.0) / [AlphaEvolve](https://arxiv.org/abs/2506.13131) (06-2025, closed) | MAP-Elites + islands + evaluator feedback around an LLM endpoint | decline as a system (needs a served LLM; we already run the loop in-kernel); the MAP-Elites archive idea is already ours (ALIFE/CREATE) | – | – |
| [FunSearch](https://github.com/google-deepmind/funsearch) (Nature 2023, Apache-2.0) | skeleton + single-threaded evolutionary loop only; no LLM, no sandbox | decline (superseded by the above) | – | – |
| [LLM-SR](https://arxiv.org/abs/2404.18400) (ICLR 2025; [code](https://github.com/deep-symbolic-mathematics/LLM-SR) MIT) | the LLM writes equation **skeletons**, constants are fitted numerically | candidate for a later INT arm: LLM writes structure, a small local search tunes the law's constants per target | could raise near-misses (5/6 matches) to hits | small |
| [CodeIt](https://arxiv.org/abs/2402.04858) (2024; [code](https://github.com/Qualcomm-AI-research/codeit)) | prioritised hindsight replay, 15 % ARC eval | already absorbed in INT-1 | – | – |
| [QDAIF](https://arxiv.org/abs/2310.13032) / [OMNI-EPIC](https://arxiv.org/abs/2405.15568) / [LLMatic](https://arxiv.org/abs/2306.01102) | an LM as mutator and as quality/diversity judge; code-written environments; QD over code | not now: our bottleneck is hitting declared targets, not judging. QDAIF is the reference when CREATE needs an AI judge for text-like media | – | – |
| [ASAL](https://arxiv.org/abs/2412.17799) ([code](https://github.com/SakanaAI/asal) Apache-2.0, JAX + CLIP) / [VLM-guided ALife](https://arxiv.org/abs/2509.22447) (09-2025) | foundation-model-scored search over Lenia and other substrates; target proposal by Gemma-3 | decline for now (CLIP download, JAX). Our ALIFE descriptors are own; ASAL's target/illumination framing is used in rec. 2 | – | – |
| [Decomposer](https://arxiv.org/abs/2607.01849) (07-2026; code and licence not stated) | symbolic music → **Strudel programs**, SFT on synthetic program–MIDI pairs, then RL on unpaired MIDI; reported more faithful than closed LLMs | watch for ARR: synthetic program-rendered pairs are unlimited, licence-clean data, which addresses F-054 (data-limited). Needs a Strudel renderer; none in repo → not now | ARR data limit | – |
| [Programmable CA](https://arxiv.org/abs/2609.06102) (09-2026) | CA rules as Python local/global functions, evolved | supports writing Lenia rules as programs (rec. 2) | – | – |

### Recommendations (at most 2; directions stay E1, INT, ARR)
1. **INT-3: test-time hindsight self-improvement on dev_new** (draft:
   `research/genesis/int3-2026-12-17/PREREG-INT3.md`).
   - Round 1 is shared by all arms. A per-world LoRA is then trained on the world's own executed and relabelled laws.
   - Primary: **TP ≥ P + 3 pp**, where P is pool lookup without learning. This separates internalisation from
     memory.
   - Evidence: SOAR's test-time iterations add about +5 % on ARC-test; TTT for few-shot learning reports up to 6×
     the accuracy of fine-tuned baselines.
2. **INT-XL (cross-media inside INT, after INT-3): the same LLM writes Lenia programs.**
   - **Medium:** a small text DSL over the in-repo numpy Lenia (`scripts/alife/lenia.py`): growth centre and width,
     ring weights, growth-function family, initial patch. Execution uses the same simulator and the ALIFE-1
     descriptor cells. No new download.
   - **Data:** every executed Lenia program is hindsight-labelled with its cell.
   - **Arms:**
     - J: one LoRA on law pairs + Lenia pairs;
     - M: Lenia pairs only, the same Lenia data;
     - ME and G: ALIFE-1/2 genome search references.
   - **Primary:** hit rate on held-out cells, J ≥ M + 5 pp.
   - **Why it differs from F-053 (XMED-1):** XMED-1 ported a *search procedure* whose model depended on Lenia's
     smooth 6-d genome. INT-XL transfers a *program-writing policy and a shared hindsight format*. That is the
     SOAR/CodeIt claim, and it is untested across media.
   - **Cost estimate:** about 0.5 CPU-h of Lenia generation inside the kernel plus about 3 T4-h.
   - **Risk:** the LoRA may not share anything between ODE text and Lenia text. The M arm makes that a clean
     negative.

## G. 12-18 pointer: after INT-1/INT-2/E1 misses
- Full survey, Codex status and paths: [EXTERNAL-ALTERNATIVES.md](../analysis-2026-12-18/EXTERNAL-ALTERNATIVES.md). Research only; nothing started.
- Key external evidence: hybrids beat either part. [HySynth](https://arxiv.org/abs/2405.15880): 58% vs unguided 40% vs LLM alone 6%. [PTB-Search](https://www.alphaxiv.org/abs/2607.04108.md): 73.2% vs 49.2%. Both use the LLM as a vocabulary/prior for search, not as the generator.
- New f-terms: residual fit + sparse distillation ([UDE](https://arxiv.org/pdf/2001.04385), PySR Apache-2.0). Library reuse must be audited ([Library Learning Doesn't](https://arxiv.org/html/2410.20274v1)).
- Proposed CPU-only paths for design review: P1 INT as A's vocabulary/prior; P2 near-miss constant fit → new-term distillation; P3 proposer portfolio inside A. New surrogate F and latent search are left to Codex.
- P2 v2 (12-18, design review only, not approved): [P2-REVIEW-BRIEF.md](../analysis-2026-12-18/P2-REVIEW-BRIEF.md). It separates (i) new compositions, (ii) opening gauss/step and (iii) new ops; separates descriptor-target residual from UDE dynamics residual; adds A+K and A(v4) controls; adds a structural-novelty test, an invention set of archive-unreached targets and a transfer test. SymTorch = PySR distillation wrapper (MIT per README; no LICENSE file).

## H. 12-18 pointer: operator/representation invention and internalisation (after F-059)
- Full survey and design (research only, design review — not approved): [TRANSFORM-INTERNALIZE.md](../analysis-2026-12-18/TRANSFORM-INTERNALIZE.md).
- Finding: most external "invention" (DreamCoder, Stitch, babble, ReGAL, ADF) is definitional abstraction = class 2, not new semantics. Only learned parametric primitives (S2KAN, Houdini, UDE) are AI-originated; LLM-proposed primitives ([ReDS](https://neurips.cc/virtual/2026/169890)) may be recall. Reuse is rarely measured; [SkillEvolBench](https://arxiv.org/html/2605.24117) finds raw trajectories beat distilled skills; [simple baselines match code evolution](https://arxiv.org/html/2602.16805v1).
- Protocol INV-P: provenance classes H / H-open / C / L-recall / L-novel / N, a hash-chained op log, and a REUSE test on sealed held-out targets against random-op, human-op (v5 plog/pdiv), raw-archive and budget controls.
- Paths: I1 cross-target shared learned primitive, I2 Stitch library with a reuse audit, I3 LLM primitive on stagnation. Internalisation: N1 amortised K policy, N2 trace distillation with in-loop updates (ThetaEvolve). System, network-alone, work-quality and efficiency metrics are reported separately.
- First absorption: Stitch (MIT).
