# RESULTS: ARR-2, pointer/copy over bars 1, 2, 4, 8 and 16 back (PREREG-ARR2.md)

- Parameters: 482,478.
- The first run crashed in sampling: the copy-source shift was wrong for sequences shorter than the lag. This
  affected only the sampling path; training and evaluation sequences are at least 15 bars long. The fix was
  committed and the run repeated with the same seeds. The validation curve was identical up to rounding.

| criterion | ARR-1 | ARR-2 | needed | result |
|---|---|---|---|---|
| 1a test bits (unseen songs) | 3.6654 | **3.2747** (−10.7%; −25.6% vs Markov) | ≤ 3.5921 | met |
| 1b OOD folk bits | 3.3755 | **2.9245** (−29.7% vs Markov) | ≤ 3.3755 | met |
| 2 \|selfsim − real\| lag 4 (real 0.115) | 0.086 | 0.083 (−3.5%) | −50% | **NOT met** |
| 2 \|selfsim − real\| lag 8 (real 0.071) | 0.051 | 0.046 (−9%) | −50% | **NOT met** |
| 3 verbatim 8-bar copy rate | 0.0% | 0.2% | ≤ 5% | met |

**Primary (all three): NOT MET.**

**Reading.**
- The copy heads make RENAT's model a much better *predictor* of arrangement:
  - −10.7% bits on unseen songs;
  - −13% on an unseen genre;
  - it uses return structure when the past is given.
- Free sampling still does not *produce* the 4- and 8-bar return structure. The gates give the copy paths
  probability, but ancestral sampling at temperature 1 rarely commits to a whole-bar repeat across all 5 roles at
  once. The per-role factorisation leaves the roles to repeat independently.
- What this points to:
  - a joint "repeat bar t−L (all roles)" decision variable;
  - or plan-level sampling (sections first, then bars). That is the hierarchical-structure lesson of Music
    Transformer / MusicVAE and of PDMX's own section data.
- This is a new prereg (ARR-3), not a tweak of this one.

Recorded as F-051.
