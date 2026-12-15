# SYN-1 prereg: sound → program. A joint program–sound representation, with search run inside it (12-15 12:45, before training)
User directive 12-15 11:18: move from single-parameter edits on artificial graphs to real composite creative problems, and fuse neural networks and algorithms inside the representation rather than as tool calls.

## Problem
Given only a target sound, write a Faust program that reproduces it.
- Program space: the INV-2 typed grammar over the full Faust stdlib. It includes feedback loops (Karplus–Strong, comb, feedback delay), physical models (marimba, modal bank, pluck), resonators, zita reverb, compressor, phaser, autowah, FM, AM, and time-varying frequency (LFO / sample-and-hold).
- So the problem combines **discrete structure design, continuous parameters, feedback and temporal evolution**. A single-parameter edit cannot solve it.

## Absorbed pattern (external, already fused)
- Synth-JEPA (Hayes et al., arXiv 2609.31024): render-free parameter search in a learned joint embedding, then refinement.
- PEACE (Braun et al., arXiv 2610.03405; code MIT, weights CC BY-NC, **weights not used**): joint audio–Faust-program embedding with a graph encoder over program structure.
- RENAT's version uses **its own small weights (~1.4 M)** and its own typed-tree encoder. It extends both to the search over **program structure** (mutation and crossover of trees), not only parameters.

## Data
- Training: `scripts/syn/gen.py` random programs, generation seeds 1001–1010 (up to 20 k).
- Rendering: DawDreamer (Faust LLVM, the same Faust compiler as Table; GPL, local research use, never distributed). Output: 4 s stereo → mid/side log-mel.
- Test targets: generation seed 777 (independently sampled programs). The hidden program is never shown to any arm.
- Table equivalence of the final renders is checked on a subset: Table Faust (fmath) vs DawDreamer.

## Model
- Typed-tree program encoder + mid/side log-mel CNN audio encoder + predictor.
- Loss: symmetric InfoNCE + MSE to the stop-grad audio embedding.

## Arms (paired per target; metric = multi-scale spectral distance MSS, independent of the learned model)
- evo8 / evo64: render-in-the-loop evolution with the same operators;
- retr8: 8 nearest training programs by audio embedding;
- **lat8:** render-free evolution inside the learned space (64 × 25 predictor evaluations, no renders), top 8 rendered;
- **lat8evo56:** lat8, then 56 render-in-the-loop renders seeded from it (total 64);
- evo512 on a 30-target subset.

## Verdicts (Wilcoxon signed-rank on per-target MSS, two-sided, 100 targets)
- **Fusion helps at equal renders:** lat8 < evo8, p < 0.01, **and** lat8evo56 < evo64, p < 0.05.
- **Render-free search beats retrieval:** lat8 < retr8, p < 0.05. Otherwise the gain is just memory lookup.
- **Efficiency leap (×8 / ×64):**
  - lat8 ≤ evo64 (median, not significantly worse) → ≥ 8× render efficiency;
  - lat8evo56 ≤ evo512 on the subset → ≥ 8× at the next scale.
- Each criterion is recorded as rejected if it fails.
- **OOD (reported, no verdict):** targets that are not grammar programs: Table random-patch renders (SENS-2 test bases, 4 s crops).
- Not claimed: aesthetic quality. This is sensory-to-structure inference plus search, the "detect → explain cause → modify" axis of the sensory directive.

## Addendum (12-15 11:50, before any training or arm result)
- **MSS floor fix.** Log-magnitude terms use a floor at −60 dB relative to the louder spectrum, not a fixed 1e-5. With the fixed floor, near-silent bins (for example the side channel of a mono program) dominated the score: Table and DawDreamer renders of the same program scored 3–11.
- **Table equivalence (8 test programs, Table claude/v2-p0-03 Faust + fmath vs DawDreamer):**
  - all 8 rendered in Table;
  - median MSS(Table, DawDreamer) **0.53** (max 1.20), vs median MSS between different programs **14.6**;
  - first-channel waveform correlation 0.94–1.00.
  - DawDreamer is used for training and search; final results can be re-rendered in Table. `table-check.json`.
- **Secondary metric "match":** MSS < 1.5, i.e. as close as the same program rendered by the two engines. Reported as a count per arm (McNemar).
- Added before results: arm **latA**, adaptive compute. The latent ranking is rendered in order and stops at the first match (MSS < 1.5), at most 8 renders. Reported as matches and mean renders used; it is the "actual compute reduction" variant, as opposed to mixing outputs.
