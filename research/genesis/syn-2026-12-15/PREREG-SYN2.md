# SYN-2 prereg: compile once, tune many — execution-fed structure + parameter search at equal wall-clock (12-16 11:15)
## Measured fact behind the design
In DawDreamer, a Faust program whose numbers are exposed as sliders compiles once; after that, each new parameter setting renders **12–51× faster** than recompiling (6 test programs; one with a heavy reverb was 1.1×). `/tmp/pspeed.py`; numbers in the results.
So structure moves (expensive) and parameter moves (cheap) should be searched at their own costs:
- structures come from memory (SYN m2 retrieval: 8 renders beat evo64, replicated twice) and from mutation;
- parameters come from CMA-ES (DIFF-1: CMA 38/100 > gradient 14/100).
Absorbed patterns: Synth-JEPA / CTAG (retrieve, then refine), DawDreamer parameter automation, CMA-ES.

## Arms (equal wall-clock per target, 1 CPU thread; MSS)
- **evoT:** render-in-the-loop evolution, recompiling every candidate.
- **retr8:** the 8 nearest remembered programs.
- **RC:** retr8, then CMA on the numbers of the 2 best structures, half the remaining time each.
- **RCS:** RC, with a structural mutation of the incumbent every 1/6 of the budget (recompile), then CMA continues on whichever is better.
- **Safety:** a structure is tuned only if its slider version renders the same sound as written (MSS < 0.3). Otherwise it is skipped.

## Plan (fast elimination first)
1. **Pilot:** 20 targets of test4 (seed 780, new), 30 s per arm. If RC ≥ retr8 on the median, go on; else stop and record.
2. **Main:** 100 targets, 60 s per arm.

## Verdicts (main; Wilcoxon two-sided; matches = MSS < 1.5)
- **Parameter tuning on remembered structures works:** RC < retr8, p < 0.01.
- **Structure + parameter beats blind evolution at equal time:** RC < evoT, p < 0.01.
- **Discrete synthesis adds to it:** RCS < RC, p < 0.05.
- Renders per second per arm are reported (the efficiency claim is measured, not assumed).

## Amendment before the main run (12-16 12:05, after the pilot gate)
- Pilot (test4, 20 targets, 30 s): RC median 4.32 < retr8 5.08 < evoT 5.53. Gate passed.
- Main run changed **before it started**: **test5 (seed 781, new), 100 targets, 30 s per arm**, not 60 s. Reason: 4 arms × 60 s × 100 targets = 6.7 CPU-hours. The pilot shows the effect at 30 s. Verdicts unchanged.
