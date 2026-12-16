# INV-6R: recheck INV-6 vs INV-4 with seed ensembles (pre-registered 12-16 20:00 KST, after F-044)
- **Models:** INV-4 trained on identical data with seeds 0, 1 and 2 (`var/inv4/g`, `g-s1`, `g-s2`).
- **Wishes and settings:** the 30 strict wishes, 3 search seeds each, the same warmed forward model.
- **Arms:** INV4 (budget 100) and INV6 (pool 500, budget 100).
- **Unit:** (model, wish, search seed), 270 pairs.
- **Pass criteria (all must hold):**
  - a sign test on pairs where the two arms differ, INV6 > INV4 with p < 0.01;
  - INV6 ahead within every model seed.
- **Also reported:** exact counts per model.
- **Unseen-combination check:** the same comparison on the 8 INV-7 test combinations (5 search seeds), reported as
  secondary.
