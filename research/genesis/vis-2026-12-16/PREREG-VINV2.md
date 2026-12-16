# VIS-INV-2: can a relation learned in the law medium solve an unseen problem in the visual medium? (pre-registered 12-16 22:08 KST)

Directive 22:02 §3. VIS-INV-1 B showed that copying weights does not transfer knowledge. This test makes the media
share **relation tokens**, not weights of media features.

## Shared relations (fixed now)
- **REGULARITY:** law regular / somewhat / irregular (spectral entropy) ↔ visual periodic / somewhat / irregular
  (autocorrelation peak). The value "irregular" is the same token in both media.
- **RATE:** law pace slow / moderate / fast ↔ visual scale coarse / medium / fine (temporal vs spatial frequency).
- **Medium-only keys:**
  - law: memory, gain, step, drift;
  - visual: density, orientation, symmetry, edges.
- **Wish encoding:** a 30-way multi-hot (6 shared + 12 law-only + 12 visual-only tokens). A **shared linear relation
  encoder** (30 → 18) feeds each medium's own INV-4-style network (its own part embeddings and decoders).

## Withheld knowledge
- Every visual training row with regularity = **irregular** is removed. The visual network never sees what
  "irregular" means in pictures. The law data keeps irregular laws.

## Arms (training seeds 0/1/2 each; the same steps and batch schedule, alternating law and visual batches)
- **JOINT-real:** law data with real labels, plus visual data without "irregular".
- **JOINT-shuf:** the same, but the law rows' regularity values are randomly permuted. The law medium then gives
  "irregular" no consistent meaning (the control for "any extra training signal").
- **VIS-only:** visual data only. The "irregular" token's encoder column is never trained.

## Test
- **Wishes:** up to 30 visual combinations with regularity = irregular that are realisable in a fresh exploration
  (100 k, seed 78, at least 2 hits), in sha256 order.
- **Settings:** budget 100, 2 search seeds.
- **Primary criteria:** JOINT-real > JOINT-shuf **and** JOINT-real > VIS-only on exact success, pooled sign tests
  over (training seed, wish, search seed), p < 0.05 each.
- **Secondary:** the share of the 100 proposals whose *measured* visual regularity is irregular (the relation hit
  rate).
- **Reading if it passes:** a relation learned only from law experience let the visual network solve visual problems
  it never had evidence for. This is a minimal form of cross-media knowledge transfer. **If it fails:** shared tokens
  through a linear encoder are not enough, and the relational-bottleneck/LABC training (absorption map) is next.
