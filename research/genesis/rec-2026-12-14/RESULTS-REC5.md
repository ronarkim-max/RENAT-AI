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

## REC-5b replication (pre-specified, frozen models, new works 16100–16399, 373 goals / 171 works, 12-15 06:10): **confirmed**
| Arm | Top-1 / 373 | Top-4 |
|---|---|---|
| **PORT** | **107** | 168 |
| LOCAL | 88 | 182 |
| NOPORT | 85 | 163 |
| B-dir | 56 | 145 |
- Item-level McNemar:
  - **PORT vs LOCAL: 45:26, p = 0.032.**
  - **PORT vs NOPORT: 48:26, p = 0.014.**
  - PORT vs B-dir: 75:24, p = 3e-7.
  - NOPORT vs LOCAL: 34:37, p = 0.81.
- Combined analysis of both test sets (secondary, pre-specified): PORT vs LOCAL 64:35, p = 0.005; PORT vs NOPORT 65:37, p = 0.007.
- **Work-level (cluster) sign test:** PORT > LOCAL in 38 works vs 20, p = 0.025; PORT > NOPORT 38 vs 19, p = 0.016.
- **Verdict:**
  - **"Topology intelligence confirmed"** (PORT > LOCAL, p < 0.05; replicated on an independent test set; work-level significant too).
  - **"Port representation needed" confirmed** (PORT > NOPORT, p = 0.014).
- **Meaning (narrowly):**
  - When the goal is identified by a path (a voice entering a particular input port), **a graph network that keeps port types does reason about the graph's structure.**
  - A graph without ports (NOPORT) is no better than having no graph at all (LOCAL). So "graph" alone is not intelligence; **a representation that keeps the meaning of connections (which output goes into which input)** is what matters.
  - This is the first confirmation in this project that the user's directive "preserve ports, types and direction" is the cause of a measured effect.
- Limits:
  - Top-4 is higher for LOCAL (182 vs 168): with multiple candidates, LOCAL's diversity recovers some.
  - Single-parameter edits, random patch works, audio only.
  - The recursion (T) effect was not tested separately.
