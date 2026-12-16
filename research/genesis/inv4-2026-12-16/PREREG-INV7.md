# INV-7: does RENAT's network grow from its own practice? Expert iteration on unseen behaviour (pre-registered 12-16 19:44 KST)

User directive 18:25 §2 and §7: the experience must become network capability, verified with exact reproducibility and
data independence. This also separates memory growth from network growth.

## Sets (by hash, fixed before any practice)
- **Realisable held-out combinations:** combinations in `law_task.is_eval_combo` (never INV-4 training targets) that a
  fresh exploration of 100,000 random compositions (seed 707) realises at least twice.
  - Excluded entirely: the 30 strict benchmark combinations (kept for their own benchmark) and the T3v3 locked
    combinations (never used).
- **Practice / test split** of those combinations by `sha256(combo)`: first byte even → practice, odd → test.
  - Practice wishes are what RENAT works on. Test wishes are never practised and never trained on.

## Practice (round 1)
- For each practice wish, INV-6 (INV-4 round 0 + forward verifier) is run with budget 100.
- **Every simulated composition becomes experience,** hindsight-relabelled with its measured categories, whatever
  the wish was:
  - stored as the composition tuple and re-audited by replay (1,000 random rows, 0 mismatches required);
  - rows whose measured combination is a **test** combination are dropped, so the test set stays unseen;
  - rows realising a practice combination are kept: that is the new knowledge.
- **INV-4 round 1** is trained from scratch on round-0 data plus practice experience, with the same recipe and
  epochs.

## Test (paired over test wishes; the same seeds)
- INV4-r0 vs INV4-r1 (network alone, budget 100), and INV6-r0 vs INV6-r1 (with the same forward model, frozen after
  warm-up).
- **Primary:** INV4-r1 > INV4-r0 on exact (sign test, p < 0.05, or at least +4 with no wish lost).
- **Control for "more data" vs "practice":** INV4-rand1, trained on round-0 data plus the same number of
  **random-composition** rows (no practice). If r1 ≈ rand1, the gain is volume, not experience directed by practice.
- **Reported:**
  - practice cost (simulations, s);
  - new combinations reached in practice;
  - memory (rows) vs network size: the network stays the same size, and only the training data grows.
