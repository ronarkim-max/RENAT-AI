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
