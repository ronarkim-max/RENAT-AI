# SELF-1 prereg: does RENAT's memory improve from its own search experience? (SOAR / CodeIt pattern; 12-16 12:20)
- **Experience:** RC search (retrieve → compile-once CMA, 20 s) on 120 practice targets (generation seed 790; disjoint from every test). Hindsight capture keeps ~15 % of all rendered (program, sound) pairs: each one is a correct pair for its own sound, concentrated around realistic targets and their near-misses.
- **Internalisation:** m3 = m2 fine-tuned for 2 epochs on (traces + an equal-sized random subset of m2's data), group batching off. Same code as m2. Nothing from test sets is used.
- **Test:** 100 new targets (test6, seed 782). retr8 with m2 vs retr8 with m3: the same 8-render budget, the same targets.
- **Verdict:** experience internalised if m3 retr8 < m2 retr8 (Wilcoxon p < 0.05), or more exact matches (MSS < 1.5, McNemar p < 0.05).
- Also reported: how many trace pairs were kept and the training cost (minutes). A gain that needs hours of search per point of improvement is reported as such.

## Amendment before any run (12-16 12:35): separate memory growth from representation learning
Three retr8 arms on test6:
- (a) m2 + original memory;
- (b) m2 + memory ∪ traces — experience as memory only;
- (c) m3 + memory ∪ traces — experience as memory and in the weights.

Verdicts:
- (b) < (a): experience helps as memory.
- (c) < (b): internalisation in the weights adds to it.
