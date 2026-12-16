# VIS-INV-3b: replication on a second relation, RATE (pre-registered 12-17 00:16 KST)

VIS-INV-3 (REG) gave real 75 vs shuffled 66 (14:5, p = 0.064). This repeats **the identical protocol** on an
independent relation, as replication and to add power.

- **RATE:** law pace (descriptor 0, peak frequency) ↔ visual scale (descriptor 4, radial spectral centroid). Both rank
  ascending: slow/coarse → fast/fine.
- **Withheld:** visual scale = **fine**. A new VIS-only proposer is trained without fine rows, with the VIS-INV-2
  recipe (3,000 steps, seeds 0/1/2) → `var/vis/v2b-visonly-*`. The experts → `var/vis/v3b-{real,shuf,vis}-*`.
- **Test:** up to 30 realisable visual combinations with scale = fine (exploration seed 78, at least 2 hits); 2 search
  seeds; budget 100; the same rerank rule (rank sum).
- **Primary:** REL-real > REL-shuf, pooled sign test p < 0.05.
- **Pooled with VIS-INV-3 (declared now):** a combined sign test of real vs shuf over both relations, reported as the
  replication summary.
