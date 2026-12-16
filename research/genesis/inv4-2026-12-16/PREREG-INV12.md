# INV-12: factorised generation (proposals per relation), ranked by RENAT's own per-key forward model (pre-registered 12-17 02:28 KST)

Lesson from the cross-media and law lines: for an unseen *conjunction*, each key's *marginal* behaviour is seen in
training. INV-4 is asked for the full conjunction at once and falls back to familiar ones. Here the proposer is
queried **once per key** with only that key specified (the others uniform, the network's soft-wish input, as in LAT),
plus once with the full wish. The pooled candidates are ranked by INV-8's own forward model: the product of the per-key
probabilities times validity.

- **Pools:**
  - 6 partial-wish pools of 120, plus the full-wish pool of 120;
  - duplicates removed;
  - ranked by the own forward model (INV-8 recipe, retrained here with the same seed and steps);
  - simulate the top 100.
- **Arms:**
  - **INV12**;
  - **INV8**: full-wish pool of 500 only, same forward model;
  - **INV4**: no ranking.
  - Models g/g-s1/g-s2; unseen 8 × 5 search seeds; strict 30 × 3.
- **Primary:** INV12 > INV4 **and** INV12 > INV8 on unseen 8, pooled sign tests p < 0.05.
