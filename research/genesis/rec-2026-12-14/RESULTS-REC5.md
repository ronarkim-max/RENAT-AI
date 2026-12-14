# REC-5 results: topology intelligence unconfirmed (direction consistent, underpowered) (12-15 04:20)
Voice-targeted goals (identify the target voice by the vmix.in*k* path; the other voices must not change). 120 goals / 53 works. Training 342 works, validation 67, 20 epochs, 0.54M parameters each.
| Arm | Top-1 | Top-4 |
|---|---|---|
| **PORT** (port-typed message passing) | **39** | 61 |
| NOPORT (graph without ports) | 33 | 58 |
| LOCAL (no connections) | 29 | 56 |
| B-dir (average-effect table) | 22 | 58 |
| Random | 13 | — |
- McNemar tests:
  - PORT vs LOCAL: 19:9, **p = 0.087**.
  - PORT vs B-dir: 23:6, p = 0.002.
  - PORT vs NOPORT: 17:11, p = 0.34.
  - NOPORT vs LOCAL: 15:11, p = 0.56.
- **Prereg verdict:** topology intelligence (PORT > LOCAL, p < 0.05) **unconfirmed**; port representation needed (PORT > NOPORT) **unconfirmed**.
- Observation: the order is exactly the hypothesized one (PORT > NOPORT > LOCAL > B-dir). Unlike REC-2, where removing the graph made no difference, here removing it costs −10. But at n = 120 this is not significant.
- **Next (pre-specified now, before any further results):** **REC-5b replication.** The same frozen models (PORT, NOPORT, LOCAL, B-dir) on **new test works 16100–16399** (up to 3 goals each). Same criterion (PORT > LOCAL, p < 0.05), and a combined analysis of both test sets is pre-specified as secondary. No retraining or tuning.
