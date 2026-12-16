# VIS-INV-1: inverse design in a second medium, and transfer from the law medium (pre-registered 12-16 20:04 KST)

User directive 18:25 §3 and §6: unseen structures, cross-media transfer, and media beyond audio.

## Medium (`scripts/vis/vmed.py`, fixed before any data)
- **Parts:** 1,000 2-D fields (64×64): gratings, radial, checker, smooth noise, spot lattices, spirals, Gaussians.
  Seed 31.
- **Composition** c = (i, a, j, b, o, s):
  - a, b: transpose or not;
  - o: one of a, b, add, sub, mul, max;
  - s: none, threshold at median, or mirror-x.
- **Measured description:** 6 keys × 3 values (density, regularity, orientation, symmetry, scale, edges) from fixed
  thresholds on FFT, autocorrelation and mirror correlations. Thresholds were set before any data.
- **Held-out combinations:** byte 0 of `sha256(key) % 8 == 0`. These never enter training.

## Data
- 120,000 random compositions (seed 5); hindsight relabelling; held-out combinations dropped.
- Replay audit: 1,000 rows, 0 mismatches required.

## A: in-medium (network trained on all data, training seeds 0/1/2, same recipe as INV-4)
- **Test wishes:** 40 held-out combinations realisable in a separate 100 k exploration (seed 77, at least 2 hits),
  taken in sha256 order.
- **Arms** (budget 100 simulations, 2 search seeds):
  - VINV;
  - VINV-shuffled (conditioned on another test wish);
  - random search;
  - part-seeded mutation: the 8 parts whose own categories best match, random pairings and ops.
- **Pass criteria:** pooled VINV > random **and** VINV > shuffled, sign tests p < 0.01, with VINV ahead in each
  training seed.

## B: cross-media transfer of the law network
- **Initialisations:**
  - **law-init:** the wish trunk (q1, q2, h3, side) copied from INV-4 `var/inv4/g`; part embeddings re-initialised
    (the vocabularies differ).
  - **scratch:** everything random.
- **Training:** the first 1,000 or 4,000 data rows; 1,500 steps of batch 256 for both arms; training seeds 0/1/2.
- **Evaluation:** the same 40 test wishes, 2 search seeds, budget 100.
- **Pass criterion:** pooled sign test law-init > scratch at either data size, Holm-corrected p < 0.05.
- **Limitation (stated now):** a positive B would still need an init-scale control, for example a trunk trained on
  shuffled law labels, before calling it knowledge transfer.
