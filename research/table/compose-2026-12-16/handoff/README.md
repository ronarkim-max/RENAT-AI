# Handoff to the AI team: law invention by composition, with failures and their dynamical causes (2026-12-16)

From the Table session, by the user's decision of 12-16 16:04: **the AI team trains; Table prepares and delivers.**
Nothing here trains an adapter, and nothing here uses the GPU. The lineage and the GPU stay with the AI team.

## What is delivered
| File | What it is |
|---|---|
| `rows.jsonl.gz` | 10,000 candidate laws (17.8 MB unpacked): half compositions of verified parts, half mutations. **Successes and failures**, each with the oracle stage, behaviour categories and descriptor (accepted only), linearization at three input levels and per-drive run facts. Every row was re-executed from its serialized JSON before being kept. |
| `rows-stats.json` | Counts by stage and split, replay mismatches (dropped), generation time. |
| `../RESULTS.md` | The invention result this builds on: 16/30 unseen behaviours vs 1/30 for mutation at 100 simulations. |
| `genesis/compose_data.py` | Regenerates the rows deterministically (`--seed 7 --n 10000`, 654 s on 2 sandbox cores). |
| `genesis/compose.py` | Composition, the forward model, design and the benchmark. |

## Fields (see the module docstring for the exact definitions)
- `law`: the program as the network writes it.
- `generator`: how it was made (compose: which parts, which states, output rule, scale; mutation: parent).
- `stage`: the oracle's verdict.
- `linear`: local facts. The resting state, how well Newton converged, the Jacobian's eigenvalues ×scale, and the
  output's sensitivity to states and input — all at u = 0, 0.5 and 1.
  - Values are squashed the way the forward model sees them.
  - **Local only.** They explain much of dead / ringing / passthrough. They do not decide global nonlinear behaviour:
    limit cycles far from rest, chaos, slow drift, saturation (the user's caution). That is why `run` is there.
- `run`: what actually happened under each drive. Output mean, std and range; the largest state reached; the
  fraction of steps where a tanh was saturated (|argument| > 3, so the law is deaf to its input there); and the
  first step a state left ±50.
- `verify.replayed`: the row's own JSON was parsed back and run again, with the same stage and the same descriptor to
  1e-9. Rows that failed this were **not written** (count in stats). The recorded program is the program that
  produced the recorded behaviour.
- `split`: `eval` = behaviour combinations held out by `law_task.is_eval_combo` (25% by hash) **plus every combination
  of the T3v3 locked evaluation targets** (49 combinations). Failures are split by law hash.
  - Train rows never carry an eval combination. The locked target texts are not used anywhere.

## What the rows already say about why laws fail (first profile, at u = 0.5)
Delivered: 10,000 rows. Stages: 4,854 accepted, 2,860 dead, 1,293 passthrough, 993 not steerable. Replay
mismatches: **0**. Split: 7,672 train, 2,328 eval.

Share of each stage showing each local or run fact:

| Stage | n | Output reads a state | Input reaches output directly | Rings (eigenvalue imaginary part) | Rest locally unstable | Very fast decay (≥20/s) | A tanh saturated >20% of steps |
|---|---|---|---|---|---|---|---|
| accepted | 4,854 | 0.91 | 0.25 | 0.05 | **0.40** | 0.11 | 0.17 |
| dead | 2,860 | **0.62** | 0.27 | 0.08 | 0.25 | **0.22** | 0.26 |
| passthrough | 1,293 | 0.97 | 0.31 | 0.03 | 0.25 | 0.08 | 0.22 |
| not steerable | 993 | 0.96 | 0.05 | 0.04 | 0.40 | 0.00 | **0.41** |

- **Dead** has three different causes:
  - an output that does not read a moving state (38%);
  - modes so fast that the state settles at once (22%);
  - saturation (26%).
  One "dead" label hides three lessons, which is why the reason must be in the training text, not just the stage.
- **Not steerable** is mostly saturation (41%): the tanh is pinned, so the input cannot move anything. The input
  almost never reaches the output directly (5%).
- **40% of the accepted laws are locally unstable at rest.** They live as bounded oscillations far from the
  fixed point. Local stability does not decide global behaviour (the user's caution, measured). A model trained only
  on "stable eigenvalues = good" would learn the wrong rule. `run` is needed alongside `linear`.

## SELF-1 lesson applied (record: genesis/integration-01, RESULTS-SELF1.md)
SELF-1's training pairs were partly mislabelled: the stored program had skipped a clamp and been rounded, so it was
not the program that produced the stored sound (about 30% of pairs off).

Here:
- each row stores the exact tree that was simulated (no rounding, no clamping on the way to the file);
- `verify.replayed` re-parses that stored JSON and re-runs the oracle: 0 mismatches in 10,000 rows (the SELF-1 audit
  bar is at most 1% of pairs off);
- the AI team should still run its own `trace_audit`-style check on a sample before training.

One more place where a recorded law and the executed one could part: Table runs the law at its control rate, with
constants printed to 1e-6 (`src/core/renat-law.ts`). RENAT's descriptors assume DT = 0.01, so a co-creation work at
`clock rate=100` reproduces them. At another rate the law's time scale shifts. Check this before using Table renders
as labels.

## Proposed training (for the AI team to decide; a preregistration draft, not a run)
The user asked for learning that understands *why* a structure behaves as it does, not only imitation of successes.
Three tasks share one model:
1. **Forward explanation (law → behaviour).**
   - Input: the law.
   - Target: the stage, the main reason in words built from `linear` and `run` (for example "state 1 saturates:
     tanh argument above 3 for 92% of steps, so the output ignores the input"), and the categories.
   - Learned from every row, failures included: 10,000 rows, about half failures.
2. **Inverse with a plan (description → parts and expectation → law).**
   - Input: the behaviour description.
   - Target: a short plan (which kinds of dynamics to combine and the expected eigen-structure) followed by the law.
   - Built from accepted train rows only. Their categories are their measured ones, so the plan cannot claim a
     behaviour the law does not have.
3. **Repair (failed law + its reason → a working law).**
   - Pairs of a failed row and an accepted row from the same parts, with the reason in between.
   - This trains the step the T3v3 repair test showed missing (0 recoveries after observation).

Measurements, on the same 60 locked T3v3 evaluation targets as T3v3 / T3v3b, greedy, one try:
- oracle pass rate and category match;
- forgetting probe v2;
- **plus the forward task scored on eval rows**: stage accuracy and category accuracy against the forward model's
  0.81 / 0.62–0.90 (does the network understand, not just write?).

Decision rule (suggested): adopt if category match improves over T3v3b in a paired comparison, pass rate does not drop
by more than 0.05, and forgetting stays under 5 percentage points.

## Costs to report alongside (the user's rigour requirement)
Report all of these, not only simulations at test time:
- simulations to make the data;
- warm-up of any predictor;
- prediction time;
- training GPU hours;
- inference tokens and time.

The composition benchmark used 6,000 warm-up simulations (83 s on 2 sandbox cores). Its targets included 13 found
only by composition (selection bias, quantified in `../RESULTS.md`).
