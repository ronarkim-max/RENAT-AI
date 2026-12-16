# INV-7 results: expert iteration. Rejected; the design was underpowered and dominated by training-seed variance (12-16 20:00 KST)

Prereg: `PREREG-INV7.md` (19:41). Scripts: `scripts/laws/inv7.py`, `var/inv4/run7.sh`. Data in `data/` (test7,
diag7, sets7, practice7-stats).

## What ran
- **Realisable held-out combinations:** only **25** (100 k random compositions, at least 2 hits each), split into
  17 practice and **8 test**.
- **Practice:**
  - 17 wishes, 1,351 sims, 35 s; 5 of 17 solved.
  - 944 rows kept; 198 dropped as test or excluded; 202 combinations reached.
  - Only **20 rows landed on practice combinations.**
- **r1 data:** 120,743 rows, replay audit 0/1000. Training 60 s, same recipe.

## Pre-registered result (8 test wishes, budget 100, one search seed)

| arm | exact |
|---|---|
| INV4-r0 | **5** |
| INV4-r1 (after practice) | 1 |
| INV4-rand1 (equal random rows) | 1 |
| INV6-r0 / r1 / rand1 | 1 / 1 / 4 |

- **Primary (r1 > r0): not met.** r1 lost 4 wishes and won none (p = 0.125, in the wrong direction).

## Diagnostic (not pre-registered; added to explain the drop)
Retrained r0 on **identical data** with seeds 1 and 2, then scored each model on the 8 test wishes × 5 search seeds
(40 tries each):

| model | exact of 40 |
|---|---|
| r0 (seed 0) | 11 |
| r0 seed 1 | 5 |
| r0 seed 2 | 7 |
| r1 | 6 |
| rand1 | 7 |

- The spread between training seeds on the same data (5–11) covers r1 and rand1 entirely.
- The 5 → 1 drop is **training-seed variance, not harm from practice.** Practice added 0.8% of the rows and 20 rows on
  the target combinations, too little to move a model retrained from scratch.
- The primary r0 (seed 0) is a favourable draw. Earlier INV-4/INV-6 single-model numbers carry the same uncertainty:
  re-measure with a seed ensemble before relying on the size of the margins. The INV-4 vs shuffled gap (14 vs 1) is
  far outside this spread; the INV-6 vs INV-4 gap (8:0) should be rechecked.
- **Secondary observation:** on these unseen combinations the forward-verifier ranking did **not** help
  (INV6-r0 1/8 vs INV4-r0 5/8). That INV-6 PASS may not extend beyond the 30 bench combinations is an open question,
  to be tested with seeds.

## Verdict
- **INV-7 rejected.** No evidence that the network internalises practice experience under this design.
- Lessons for the next design:
  1. Use a seed ensemble (at least 3 trainings) and several search seeds.
  2. Practise until practice actually yields target-combination rows: more attempts and **fine-tuning** rather than
     retraining from scratch.
  3. Use a larger realisable held-out set, from more exploration.
