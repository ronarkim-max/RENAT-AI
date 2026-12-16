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
