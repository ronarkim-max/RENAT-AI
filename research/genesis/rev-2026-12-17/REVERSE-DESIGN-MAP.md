# Reverse design of external creative work into RENAT-editable structure: technology map (12-17 07:35 KST)

Directive 07:16. The goal is not a MIDI dump or stem splitting. RENAT should *understand* an external work: separate,
transcribe, recognise and parametrise each layer, reconstruct it as an editable Act/graph structure, and absorb the
knowledge it shows. Below is what exists, per layer, with rights. **Downloads beyond Demucs and Basic Pitch need
approval.**

## Music
| layer | strongest open options found | rights (weights) | role for RENAT |
|---|---|---|---|
| source separation | **HTDemucs** (approved, evaluation); **BS-RoFormer / Mel-RoFormer** via ZFTurbo *Music-Source-Separation-Training* (MIT code; repackagers describe 4-stem weights as MIT but trained on MUSDB18-HQ, and the training data of a 53-stem MVSep model is undisclosed) | Demucs: unclear/NC; RoFormer: varies | stems = the layers of the Act graph |
| multi-instrument transcription | **MuScriptor** (Kyutai/Mirelo/IRCAM, 2026; 1.3 B; onset F1 60.4 vs YourMT3+ 32.5 in its card) | **weights CC-BY-NC** (code MIT) | notes plus instrument per layer: the best structure extractor, evaluation only |
| | **YourMT3+** (QMUL; MoE, multi-channel decoder; reproducible code) | to check | |
| | **Basic Pitch** (approved; Apache-2.0 code) | not stated separately | fast per-stem notes, instrument-agnostic |
| metre and form | **All-In-One** (`allin1`: tempo, beats, downbeats, functional sections such as intro/verse/chorus; runs on demixed audio) | to check | Act sections: form as RENAT plans it |
| timbre, sound design | **Modulation Discovery with DDSP** (WASPAA 2025: recovers modulation curves, interpretable); **equivariant flow matching for synth inversion** (ISMIR 2025, Surge XT); **Instrumental** (2026, CMA-ES + a 28-parameter differentiable subtractive synth); InverSynth; Sound2Synth | mostly research code | **the "raw sound" fix: invert a stem's timbre into RENAT's own Faust instrument parameters and modulation curves** |
| generation internals | ACE-Step 1.5 (approved, evaluation): the LM writes a blueprint, the DiT renders | MIT | teacher for blueprint, form and arrangement; evaluation only |

## Other media
| medium | reverse-design technology | note |
|---|---|---|
| vector images | **StarVector** (image → SVG code; RLRF follow-up at NeurIPS 2025); **OmniSVG** (3B, weights released 2025-07; 2 M-pair MMSVG dataset) | image → editable programme; licences to check |
| 3D shape | **ShapeAssembly** (shape → programme), **ShapeCoder / ShapeMOD** (abstraction discovery, e-graphs), **ShapeLib** (LLM-designed shape libraries), **ProcGen3D** (image → procedural graph), CAD reconstruction (image-to-CAD; **ICAD** search-based mesh → CAD) | this is library learning in another medium: directly relevant to INV-10/11's open problem |
| buildings | ArcPro (points → architectural programmes), visual-to-executable procedural reconstruction (2026) | |
| artificial life | **ASAL** (Sakana/MIT: foundation-model-guided search in Lenia, Boids, Particle Life, Game of Life, NCA; open code); **ASAL++** (an FM proposes new evolutionary targets) | RENAT's law medium is an ALife substrate. ASAL's "illumination with an FM embedding" is the QD-in-learned-space pattern RENAT already uses |

## Composition, modularity, transfer (directive §3)
- **Modular deep learning** (Pfeiffer et al.): modules plus routing.
  - Learned routing is unstable; fixed routing often wins.
  - This matches our finding that transfer must be **gated per relation and operator**.
- **Discovering modular solutions that generalise compositionally** (hypernetworks): module identification gives
  compositional generalisation.
- **Vector networks** (2026): sparse inference over rank-1 components.
- **Block-operations / Multiplexer:** poor routing causes poor compositional generalisation.
- **Modular meta-learning:** modules plus a structure search.
- **Design consequence for RENAT:** one module per *relation × operator*, shared across media only where the
  pairwise gate (VIS-INV-6/7) passes; pass-through modules shared freely (VIS-INV-9). This is a concrete modular
  architecture built from our own evidence, not a borrowed slogan.

## First concrete step (pre-registered in `PREREG-REV1.md`)
- **Calibrate the pipeline on music whose structure RENAT knows exactly** (its own CREATE-5 pieces, with every note
  event recorded), then apply it to ACE's pieces.
