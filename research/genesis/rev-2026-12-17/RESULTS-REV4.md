# RESULTS: REV-4, production-layer recovery (PREREG-REV4.md)

## Component accuracy on C5 (truth known; ±1 step)
| piece | kick F | snare F | hat F | brightness ρ |
|---|---|---|---|---|
| s41 | 0.19 | 0.18 | 0.00 | 0.28 |
| s42 | (see json) | | | |
| s43 | 0.86 | 0.08 | 0.12 | 0.27 |
| s44 | 0.72 | 0.61 | 0.89 | 0.19 |
| s45 | 0.73 | 0.55 | 0.99 | −0.21 |
| s46 | 0.46 | 0.37 | 0.85 | 0.37 |

- The drum pattern is recoverable where drums are present (hat up to 0.99, kick up to 0.86).
- Brightness is **not** recovered (ρ −0.2 to 0.4): the mix's spectral centroid is dominated by which notes and
  layers sound, not by the filter automation.
- s41 is the piece allin1 also could not grid (3 downbeats).

## Identification
| set | learned space | chroma+onset | ratio d(own)/d(nearest other) | REV-1 baseline |
|---|---|---|---|---|
| C5 (P1) | **4/6** | 4/6 | 0.85 | 3/6, ratio 1.03 |
| ACE (P2) | **2/6** | 4/6 | 1.40 | 2/6 |

**P1 NOT MET. P2 NOT MET.**
- On C5 the recovered layer moved identification from 3/6 to 4/6 and the ratio from 1.03 to 0.85, still short of
  the true-globals ceiling (6/6, 0.57).
- On ACE, the learned-space identification did not improve, and the ratio got worse.

## Reading
1. Of the production channels, only the drum pattern was recovered well. Brightness, effects and mix balance were
   not, and these carried the rest of the REV-3 gain.
2. On ACE, RENAT's renderer cannot produce ACE's sound regardless of the structure fed to it. Analysis is no longer
   the binding limit; **RENAT's own sound-making capacity is.**
3. Per the 12-17 directive ("don't repeat small variants; look for much stronger external solutions first"), the
   reconstruction-by-identification line stops here.
   - The next work moves to absorbing external *generative* structure knowledge (arrangement and texture models,
     open data under clear rights) and to separately testing reconstruction, transfer and originality.

Recorded as F-049.
