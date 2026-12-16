# SELF-1 results: one round of experience internalisation changed nothing measurable (12-16 13:20)
- **Experience:** RC search on 120 practice targets (seed 790), 20 s each. 4,471 hindsight (program, sound) pairs kept (15 % sample).
- **Fine-tune m2 → m3:** 2 epochs on traces plus an equal random subset, 53 s on CPU.
- **Test:** test6 (seed 782, 100 targets), retr8.

| Arm | median MSS | mean | exact | < 3 |
|---|---|---|---|---|
| (a) m2, original memory | 5.37 | 5.095 | 6 | 15 |
| (b) m2, memory + traces | 5.37 | 5.080 | 6 | 15 |
| (c) m3, memory + traces | 5.27 | 5.088 | 6 | 15 |

## Verdicts
- **Experience helps as memory:** (b) vs (a), 4 of 7 differing targets, p=0.40 — **rejected.**
- **Internalisation adds to it:** (c) vs (b), 11 of 20, p=0.82 — **rejected.**

## Why, and what changes next (not a variant of the same)
- 4.5 k traces against 43.5 k memories cluster around 120 practice targets. New targets rarely land near them, so neither memory nor weights changed for 80–93 % of test targets.
- SOAR and CodeIt get their gains over many rounds and from far more search per round, and their test tasks share structure with the training tasks.
- Here the targets are independent random programs, so "experience" can only teach general skill, not task overlap. That is the realistic setting for creation, and one round at this scale is too small.
- **Kept:** the trace capture and fine-tune path (53 s per round).
- **Next round should store the search *outcomes*** (target sound → best program after CMA) as memory. Those are the hard-won solutions; ~15 % of all intermediate renders is mostly noise around them. Run it when there is real creative demand (user targets), not as another synthetic round.

## Contamination audit (12-16 ~14:30): SELF-1 training data was partly mislabelled; data and m3 quarantined
- **Cause:** traces stored `Compiled.program(x)`, which before the 12-16 fix skipped the slider clamp and rounded to
  4 decimals. The stored features belong to the sound actually rendered (the slider version), so some pairs are wrong.
- **Audit** (`scripts/syn/trace_audit.py`, 400 random pairs per file): each stored program was re-rendered and its
  features compared with the stored ones (mean absolute difference).
  - Noise baseline: the same program rendered twice and stored as float16 has a median of 0.0012 and is never above 0.05.
  - trace10: 29.5% of pairs above 0.05 and 9.8% above 0.2.
  - trace11: 31.3% above 0.05 and 14.3% above 0.2.
- **Consequence:** about 30% of the 4,471 hindsight pairs are noticeably mislabelled. The SELF-1 verdict ("rejected")
  is therefore not a clean test of hindsight learning; it is recorded as **inconclusive because of contaminated data**.
- `trace10/11` and `m3` are marked `QUARANTINED` and are not reused. Any new hindsight data must be regenerated with the
  fixed `syn2.py` and must pass this audit (at most 1% of pairs above 0.05).
