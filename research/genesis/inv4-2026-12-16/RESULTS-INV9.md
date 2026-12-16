# INV-9 results (12-17 00:00 KST): test-time learning from the network's own attempts. Rejected; it hurts on unseen

Prereg: `PREREG-INV9.md` (22:18, amendment 22:21). Script: `scripts/laws/inv9.py`. Summary:
`data/inv9-summary.json`.

| set | INV4 | INV9 | INV9 vs INV4 | seconds per wish |
|---|---|---|---|---|
| strict 30 (270 pairs) | 122 | 123 | 32:31, p = 1.0 | 0.45 vs 2.21 |
| unseen 8 (120 pairs) | **32** | **18** | **10:24, p = 0.024 (worse)** | 0.50 vs 1.29 |

- **Per model, strict:** 40/41, 43/40, 39/42. **Unseen:** 17/7, 5/3, 10/8.
- **Rejected.** No gain on the strict set, and a significant loss on unseen combinations.
- **Why (reading, not tested):** hindsight labels from the proposer's own failed attempts teach it to produce what it
  already produces. On an unseen combination, every attempt is labelled with a *different* combination, so
  fine-tuning pulls the heads further toward familiar ones. This is self-reinforcement, the failure the
  DreamCoder/LILO literature counters with abstraction (library learning) rather than with raw replay.
- **Kept as a negative result.** Per-wish test-time learning on near misses is not the route to compositional
  generalisation here.
- **Pattern across INV-5, INV-7, INV-8 and INV-9:** gains on the strict set do not extend to unseen combinations. The
  bottleneck is a model of the *combination* of keys. The next law step must change that representation:
  - execution decomposition: predict and realise one key group at a time, then compose;
  - or relation-level factorisation, as in VIS-INV-3, which helped there.
  - More of the same proposer or verifier will not do it.
