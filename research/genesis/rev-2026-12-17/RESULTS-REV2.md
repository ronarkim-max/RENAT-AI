# RESULTS: REV-2 (PREREG-REV2.md)

## REV-2a: structure channel alone (chroma + onset profile per 4 s window)
| arm | identified (of 6) |
|---|---|
| REV-1 reconstruction | **3** |
| random-instrument arm | 4 |

**Primary (≥5/6): NOT MET.**
- The reconstruction's own-piece distance falls below the mean of the other pieces in 3 of 6. It wins clearly only on
  a1, a5 and a6.
- The transcribed notes and arcs carry some identity, at about the same level whatever instruments render them. The
  structure channel is lossy, as REV-1 A predicted (F1 0.14).

## REV-2b: timbre inversion (per role, (1+12)×3 evolution in the learned space), then the REV-1 test
- **Stem fit improved strongly.** The distance of each role's demo to its stem fell in 24 of 24 role fits:
  - ground: about 0.52 → 0.26;
  - air: about 0.50 → 0.24;
  - body: 0.46 → 0.40;
  - motion: 0.35 → 0.31.
- **Piece identification got no better:** 1/6 (a4 only). The mean d(own) was 0.220, against 0.210 in REV-1 B.

**Primary (≥5/6): NOT MET.** **Secondary (lower mean d(own)): NOT MET.**

## Reading (both parts)
1. Making each instrument sound more like its stem, judged on a 4 s solo demo, does not make the whole piece more
   like its source. The piece-level window embedding is set by the mix: which layers sound together, their balance,
   the density and the performance texture. Our reconstruction fixes the levels at the stem's RMS arc and plays a
   noisy note skeleton. Solo-demo timbre matching does not reach that.
2. Identity, measured honestly, needs the arrangement and the performance channel (dense rhythmic texture,
   articulation, mix balance), not more notes or better patches. This matches the listener's page-3 complaint: no
   flow within sections.
3. External quality, dissected from this: ACE's distinctiveness lives in the mixture-level texture over time. That is
   the place RENAT's composer is weakest, and where the next own-network work should go: a learned arrangement and
   texture model conditioned on section, rather than rule-based events.

Recorded as failures F-046 (2a) and F-047 (2b).
