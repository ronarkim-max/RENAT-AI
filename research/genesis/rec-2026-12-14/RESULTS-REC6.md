# REC-6 results: long modulation paths — depth, topology and recursion all rejected (12-15 12:00)
509 goals on new works 16700–17199. Hidden edits are on modulator sources only (3–5 hops to the voice). The REC-5c models are frozen.

| Model | top-1 / 509 | vs LOCAL (McNemar disc., p) |
|---|---|---|
| T1 (1 round) | **154** | 66:65, p=1.00 |
| T3 | 142 | 73:84, p=0.42 |
| T8 | 143 | 48:58, p=0.38 |
| F8 (non-shared 8) | 135 | 47:65, p=0.11 |
| LOCAL (no graph) | 153 | — |

## Verdicts
- **Depth needed:** rejected. T8 vs T1 57:68, p=0.37; T3 vs T1, p=0.29.
- **Topology:** rejected. T8 vs LOCAL, p=0.38. On this task the port graph is no better than no graph.
- **Recursion efficiency:** T8 ≥ F8, so it holds (143 vs 135, n.s.).

## Interpretation (hypothesis, not measured)
- REC-5's port advantage (PORT > LOCAL p=0.003 pooled) applies when the target **port and voice** must be identified.
- When the goal is a change in modulation movement, a per-parameter effect model (LOCAL) is just as accurate. The modulator parameters' own identity (m\*, rate/depth) already carries the answer, and the path does not need to be read.
- So the earlier REC-6 framing — "long paths need deep message passing" — is **not supported**. What a hard structural problem looks like has to come from real works (feedback, cross-voice interaction, time-varying routing), not artificial long paths. That is the next step (§1 of the 12-15 directive).
