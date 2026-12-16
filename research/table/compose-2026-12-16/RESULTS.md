# Invention by learned composition (2026-12-16)

`genesis/compose.py`. Question: can RENAT produce laws whose behaviour **no remembered law has**, efficiently —
not by picking from memory, not by blind mutation.

## Method
- **Parts.** RENAT's 1,061 verified two-state laws (T3v3 archive, oracle-admitted, descriptors measured).
- **Composition.** State 0 runs one law's equation for one of its states (its partner becomes state 1). State 1 runs
  another law's equation the same way. Two dynamics that never met now drive each other.
  - The output reads either law's output, or a sum, difference, product or max of the two.
  - The time scale is either law's, or their geometric mean.
- **Library growth (`--grow`).** Every verified invention becomes a part for the next ones.
- **Forward model.** It answers, before anything runs, whether a composition will pass the oracle and what each of
  its six behaviour categories will be.
  - Features: the parents' measured descriptors and the structural choices, plus a **linearization**. For a low,
    middle and high input, Newton finds the resting state; the Jacobian's eigenvalues there (×scale) give decay
    and ringing; output sensitivities are added. About 1.5 ms per law, no simulation.
  - Heads: gradient-boosted classifiers.
  - Accuracy on 2,000 held-out compositions (MLP heads on the same features, then MLP heads without the
    linearization):

    | Head | Boosted, with linearization | MLP | MLP, no linearization | Majority guess |
    |---|---|---|---|---|
    | valid | 0.81 | 0.73 | 0.65 | 0.51 |
    | pace | 0.90 | 0.85 | 0.77 | 0.70 |
    | memory | 0.81 | 0.71 | 0.69 | 0.63 |
    | regularity | 0.74 | 0.64 | 0.64 | 0.53 |
    | drift | 0.71 | 0.64 | 0.56 | 0.54 |
    | step | 0.64 | 0.59 | 0.53 | 0.37 |
    | gain | 0.62 | 0.55 | 0.49 | 0.34 |

  - The linearization (symbolic insight into *why* a law dies, rings or passes through) is what lifted it.
- **Design.** For a wanted behaviour, the forward model ranks 1,500 random compositions by P(valid)·P(categories),
  and the best are simulated in batches of 20. Every simulation is experience; the model is refitted between wishes.
  The oracle stays the judge.

## Coverage: new behaviour combinations per 20,000 simulations (`coverage-20k.json`)
Memory covers 114 of 729 combinations.

| Generator | Valid | Combinations | New (absent from memory) |
|---|---|---|---|
| Random laws | 1,178 | 123 | 57 |
| Mutation of memory | 8,815 | 237 | 124 |
| Composition of memory | 10,420 | 283 | **172** |

## Unseen-wish benchmark: 30 combinations absent from memory, each known to exist, same 100-simulation budget
Same targets (seed 0) in both rows below.

| Method | Exact (6/6) | Mean match | Mean simulations |
|---|---|---|---|
| Memory nearest | 0 | 0.82 | 0 |
| Mutation from 8 nearest (v2 deep path's search) | 1 | 0.82 | 98 |
| Blind composition | 0–2 | 0.76–0.77 | 97–100 |
| **Learned composition** | **14** | 0.91 | 66 |
| **Learned composition + library growth** | **16** | 0.92 | 63 |

- One-time cost: 6,000 warm-up simulations, 83 s on this 2-core sandbox.
- Bias check: 13 of the 30 targets had been found only by composition in the exploration. On the 15 that mutation's
  own exploration had also reached, learned composition solved 9 and mutation 1. On the 4 that only mutation had
  reached, composition solved 0. Composition does not cover everything; the two generators should be ranked
  together (next).

## The requested example: a slow regular law × a slow law that grows (drift up), unseen pair
- All 72 compositions were predicted, then run.
- Validity was predicted right for 56 of 72. Categories were predicted right for 67 of 72 (pace 12/12, memory 12/12,
  gain 12/12, step 12/12, regularity 11/12, drift 8/12 over the 12 valid ones).
- Example: state 0 is A's driven equation; state 1 is B's growth equation fed by it; the output is
  sin(min(s0, s0)) + s0. Predicted slow, regular, medium memory, up, up, drift up; measured exactly that.

## What this is not
- The forward model is boosted trees on hand-built features, not yet a network inside RENAT's generator.
- Next: distil it into the generator, so the adapter writes such compositions directly (the failures and their
  linearized reasons as training signal).
- Laws stay inside RENAT's operator grammar. Inventing new operators is not done here.
