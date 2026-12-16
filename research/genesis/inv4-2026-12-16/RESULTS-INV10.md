# INV-10 results (12-17 00:12 KST): library learning with a zero-shot proposer. Rejected

Prereg: `PREREG-INV10.md` (00:00). Script: `scripts/laws/inv10.py`. Summary: `data/inv10-summary.json`.
- **Libraries:** 899 curated compositions (up to 3 per each of the 334 training combinations; all valid) and 899
  random valid compositions.

| set | base (1,061 parts) | + curated library | + random library |
|---|---|---|---|
| unseen 8 (120 pairs) | **32** | 24 | 18 |
| strict 30 (270 pairs) | 122 | 114 | 118 |

- **Sign tests, unseen:** curated vs base 12:20 (p = 0.22); random vs base 8:22 (p = 0.016, worse); curated vs random
  13:7.
- **Rejected.** Growing the vocabulary without retraining the proposer makes things worse. Random parts dilute the
  proposals (−44% on unseen). Curated parts are less harmful but do not help.
- **Reading:**
  - The new parts reach the network only through their descriptors, with zero ID embeddings. The proposer's
    probability mass spreads over 1,900 more choices it cannot tell apart well.
  - Library learning in DreamCoder works because the recognition model is *retrained* on the grown library (the
    sleep phase).
- **The honest next step is that sleep phase:** retrain the proposer on hindsight rows of compositions that use
  library parts (two-level). This is a larger training run, a deliberate design decision rather than a quick
  variant, and it is queued as INV-11.
