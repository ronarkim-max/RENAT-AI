# VIS-INV-1 results (A scored 20:30 KST; B pending)

Prereg: `PREREG-VINV1.md` (20:04). Code: `scripts/vis/vmed.py`, `scripts/vis/vinv.py`, `var/vis/run.sh`.

## Data
- 120,000 random compositions → 107,908 hindsight rows. 9,451 rows on held-out combinations dropped.
- Replay audit: 0/1000 mismatches. 1,000 parts. Each network has 427,282 parameters; training takes about 285 s on
  2 cores.
- **Deviation (stated):** the separate exploration (100 k, seed 77) found only **25** realisable held-out combinations,
  not 40. All 25 are used.

## A: in-medium, on held-out combinations never seen in training (25 wishes × 2 search seeds, budget 100)

| arm | exact of 50 |
|---|---|
| VINV training seed 0 / 1 / 2 | **46 / 47 / 45** |
| VINV conditioned on another wish (shuffled) | 2 / 2 / 2 |
| part-seeded mutation | 23 |
| random search | 8 |

- **Each training seed separately:**
  - vs random: 38:0, 39:0, 37:0 (p ≤ 1.5e-11);
  - vs shuffled: 44:0, 45:0, 43:0.
- **Pooled (150 units):** vs random 114:0 (p = 1e-34); vs shuffled 132:0; vs seeded mutation 71:2.
- **A: PASS.**
  - RENAT's own network, trained only on hindsight-relabelled experience, realises visual-structure combinations it
    never saw as targets.
  - The result is stable across training seeds (45–47), unlike the law medium (F-044).
- **Not claimed:**
  - This medium is easier than the law medium. Random search alone gets 8/50 here, against 5/30 for mutation-100 on
    laws.
  - Category-level wishes are coarse. Graded or descriptor wishes, and aesthetic intent, are untested.

## B: cross-media transfer of the law network's wish trunk (scored 21:54). **Rejected**
25 unseen wishes × 2 search seeds, budget 100; training seeds 0/1/2; 1,500 steps for both arms.

| data rows | law-init exact (seeds 0/1/2) | scratch exact (seeds 0/1/2) | law > scratch (units won:lost) |
|---|---|---|---|
| 1,000 | 18 / 21 / 15 | 20 / 18 / 20 | 12:16 (one-sided p = 0.83) |
| 4,000 | 27 / 27 / 24 | 30 / 26 / 29 | 10:17 (p = 0.94) |

- **No transfer**, and slightly worse at 4 k. The law medium's wish trunk does not carry knowledge that helps the
  visual medium; it acts, if anything, as a mildly bad initialisation.
- **Reading:** what INV-4 learned is medium-specific (its 18-dim wish vector means law categories). Only the *method*
  transfers, and A showed that it works in the new medium from scratch.
- **Cross-media transfer of knowledge needs shared semantics**, for example wishes in a common descriptor space, or
  concepts such as "periodic" or "regular" mapped across media. Copying weights is not enough. Learning curve for the
  record: 1 k rows give about 18/50, 4 k about 27/50, and the full 108 k give 46/50.
