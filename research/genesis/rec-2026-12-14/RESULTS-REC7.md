# REC-7 results: adaptive computation rejected (the halting gate collapsed); joint training lifts the port GNN on REC-5c (12-15 12:00)
Joint training on rec-all (500 works) + rec5-all (342 works), 20 epochs.

| Model | REC-5c test top-1 / 373 (primary) | REC-2 test top-1 / 114 (secondary) | mean rounds |
|---|---|---|---|
| ADAPT (LOCAL round 0 + halting gate) | 92 | 43 | **0.0 on both** |
| JOINT8 (always 8 rounds) | **112** | 37 | 8 |
| JOINTLOCAL (0 rounds) | 93 | 37 | 0 |
| Specialist PORT/T8 (REC-5c) | 94 | — | 8 |
| Specialist LOCAL | 85 (REC-5c) | 46 (REC-2) | 0 |
| Specialist G-R (REC-2) | — | 44 | — |

## Verdict: **adaptive computation rejected**
- The halting gate stopped at round 0 on all 487 problems, so ADAPT never used message passing. With a ponder cost of 0.01, the gate collapsed to "always stop". The per-family rounds criterion therefore fails.
- ADAPT < JOINT8 on REC-5c: 92 vs 112, disc 14:34, p=0.0055.

## Unplanned but measured findings (no verdict claimed; not in the prereg criteria)
- **JOINT8 > the specialist T8 on REC-5c:** 112 vs 94, disc 39:21, p=0.027.
  - It also beats LOCAL (p=0.0013) and JOINTLOCAL (p=0.030).
  - Adding the REC-2 data (500 more works) helped the port GNN on port tasks. This is transfer between data, or simply more data.
- **REC-2 test:** JOINT8 is 37 vs specialist LOCAL 46 (p=0.064), and vs G-R 44 (p=0.17). The joint model loses some single-intent edit accuracy; not significant, but in the unfavourable direction.
- Port reasoning still pays under joint training: JOINT8 vs JOINTLOCAL on REC-5c, p=0.030.

## Next
- Prevent the gate collapse:
  - a lower or annealed ponder cost;
  - a per-family target computation (no family label at test time);
  - or replace halting with a learned **mixture** of the LOCAL and JOINT8 readouts (soft gate, no ponder cost). The mixture is the cheaper test.
- Expected value of a mixture, if the gate learns: about 112 on REC-5c and about 44 on REC-2. Not run.
