# INV-3 results: invented rules exist but did not make search better (12-16 13:20)
- **Wake corpus:** 498 best programs (5 arms × 100 test2 targets).
- **Abstraction:** each pattern counted once per task. A first version counted near-copies found by several arms for the same target and produced spurious 7-operator "rules"; it was fixed before any test3 run.
- **Library:** 12 macros, each recurring in 2–4 different tasks. Examples:
  - `comp(marimba)` — 4 tasks;
  - `wah(pluck)`, `wah(noise)`, `rev(noise)`, `reson(lfn, marimba)`, `dist(pluck)`, `delay(marimba)`, `comp(saw(lfo))` — 3 tasks each;
  - `delay(dist(pluck))`, `reson(c, bp(lfn, noise))`, `comp(comp(pluck))` — 2 tasks each.
  These are **RENAT's first self-abstracted expression rules**: small, and modest in kind (processor + exciter pairs).

| test3 (seed 779, 100 targets) | median MSS | mean | matches < 3 |
|---|---|---|---|
| evo64 (base prior) | 5.93 | 6.62 | 0 |
| evoL64 (library prior, p=0.3) | 6.05 | 6.56 | 2 |

- **Verdict: the library helps search — rejected.** evoL better on 47/100, p=0.56.
- **Invention measures (300 programs per prior, same seeds; deviation: 300, not 1,000):**

| Prior | valid | diversity (mean pairwise distance) | novelty (median nearest-memory distance) |
|---|---|---|---|
| base grammar | 0.873 | **0.778** | 0.0121 |
| + invented library | **0.903** | 0.701 | **0.0160** |

  - The invented rules make more programs sound, and their sounds sit **further from memory** (+32 % nearest-neighbour distance).
  - But overall **diversity drops** (−10 %): the library concentrates sampling on fewer families.
  - These are descriptions, not quality claims.

## Reading
- With 100 solved tasks the abstractions are too few and too shallow to change a 64-render search.
- DreamCoder-scale gains come from many iterations of wake → abstract → *dream* (retraining the recognition model on library samples), not one abstraction pass.
- Next round options: iterate wake–sleep with the library in the recognition model (dreaming), and mine abstractions over *higher-quality* solutions. Today most solutions are still far from their targets (median MSS 5–6), so the corpus they are mined from is weak.
