# EMB-A2 results: algorithm-inside-the-representation (H) beats both pure rules and a pure learned model (12-16 09:10)
| | testA full (held-out works, harsher timing/occlusion) | target | p95 latency (1 CPU thread) | testB full (unseen paraphrases) |
|---|---|---|---|---|
| R rules (late fusion) | 0.932 | 0.932 | 0.02 ms | 0.000 |
| L learned only | 0.518 | 0.520 | 2.1 ms | 0.063 |
| **H learned + rule evidence** | **0.978** | **0.987** | 1.8 ms | 0.122 |

- testA, McNemar:
  - **H > R: 33:5, p = 4e-6 — confirmed.**
  - **H > L: 282:6, p < 1e-60 — confirmed.**
- **Latency:** p95 ≤ 10 ms met (≈2 ms; no LLM in the fast path).
- **Where H gains over R:** reference resolution under timing jitter and occlusion.
  - deictic 0.993 vs 0.898;
  - far 0.957 vs 0.870;
  - "again" 0.987 vs 0.857.
  - The learned layer weighs the pointer evidence across all word times instead of trusting one instant.
  - Amount (pinch magnitude) is not better: H 0.875 vs R 0.891.
- **L alone cannot learn the geometry** from raw 60 Hz samples with 6 k examples (target 0.52). The rule cascade's evidence is what makes learning efficient. This is the neural + algorithm fusion the 12-16 directive asks for, measured.
- **testB (unseen Korean paraphrases):** every arm fails (≤ 0.12).
  - With no pretrained language knowledge, new wording is not understood. H still finds the referent often (target 0.717, mostly from pointer evidence), but not the requested change (attr 0.19).
  - The fix is absorbing a multilingual text/speech encoder. Any download needs approval.

## Limits (stated plainly)
- Fixtures are template-generated: synthetic Korean, a synthetic pointer, a simulated layout over real works. Not tested with real speech or a real webcam.
- The candidate set is voices only (not every node/parameter).
- The mapping from intent to concrete ops is left to the existing edit models.
- Next, with Table E0/E1:
  - align the input event schema (timestamp, source, frame, confidence, target ref, revision) with Table's take/events, so the same resolver runs on recorded real input;
  - add a pretrained language encoder;
  - measure end-to-end latency in the live loop.
