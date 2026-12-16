# AUD-INV-1: the same inverse-design method in the third medium (1-D textures) (pre-registered 12-17 03:08 KST)

A replication of VIS-INV-1 A in the texture medium (`scripts/aud/amed.py`), code `scripts/aud/ainv.py` (a copy of
`vinv.py` with the medium swapped).
- **Data:** 120 k random compositions (seed 5), hindsight relabelling. Held-out combinations (`sha256 % 8 == 0`) are
  dropped. Replay audit 0/1000.
- **Training:** the same network and recipe as VINV, seeds 0/1/2.
- **Test:** up to 40 held-out combinations realisable in a separate 100 k exploration (seed 77, at least 2 hits); 2
  search seeds; budget 100. Arms: network, shuffled wish, random search, part-seeded mutation.
- **Primary:** pooled network > random **and** network > shuffled, sign tests p < 0.01, network ahead in each training
  seed.
