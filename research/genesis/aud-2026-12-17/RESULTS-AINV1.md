# AUD-INV-1 results (12-17 03:17 KST): PASS, at ceiling

Prereg: `PREREG-AINV1.md` (03:08).
- **Data:** 92,482 rows (25,528 held-out rows dropped); audit 0/1000. 49 realisable held-out combinations, of which 40
  were used. Training 53 s per seed.

| arm | exact of 80 |
|---|---|
| network, seeds 0 / 1 / 2 | **80 / 80 / 80** |
| shuffled wish | 6 / 5 / 7 |
| part-seeded mutation | 47 |
| random | 18 |

- Pooled: vs random 186:0, vs shuffled 222:0, vs seeded 99:0. **PASS.**
- **Not claimed:** the network sits at the ceiling. This medium's held-out combinations are easy (random search alone
  gets 23%), so the result shows the method carries over, not how far it goes.
- **Method generality is now shown in three media:** laws (INV-4), images (VIS-INV-1 A) and 1-D textures (AUD-INV-1).
- **The difficulty ordering on unseen combinations is laws ≫ images > textures.** That matches each medium's measured
  combinatorial difficulty, not the method.
