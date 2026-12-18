# Model criticism, generation and revision · 2026-12-18

Prereg 223e554. Main 488e23b. Claude genesis/integration-01 1a3395e:
P2 install and CODEX-COMPLEMENT B1/B2, no new P2 twin corpus found on that
branch. No P2 environment access or duplicate symbolic engine. Self-check only.
Related implementations [FunctionEncoder](https://github.com/tyler-ingebrand/FunctionEncoder)
(learned basis reconstruction), [BayesFlow](https://github.com/bayesflow-org/bayesflow)
(simulator-based inference) and [symbolic deep learning](https://github.com/MilesCranmer/symbolic_deep_learning)
(structural extraction). Original Genesis implementation, no imported weights.
No claim to reproduce these systems or invent a symbolic law.

## Matched protocol

Retain contact_design quantized noise, action set and 60 hypotheses. Each
system gets 6 unit resets and 2 tests, squared norm sum 8, no physical latency
model. Precomputed counters for all 16 directions, only chosen bins observed.
Score at 32 distinct off-grid directions. Negative log marginal likelihood
sums predictive surprises, while entropy conditions on the old hypothesis
space being adequate. Separate 95th percentiles on 2048 base devices, strict
exceedance. Trigger is an anomaly signal, not proof of causal misspecification.
Calibration moves with noise and intervention policy.

A 32-input masked encoder learns a 64-dimensional latent and 48-value
nonnegative field decoder on 4096 random tanh fields and 4096 base devices.
No new family examples in training. At each test, query largest remaining
disagreement with old predictive mean. Score the two predictions BEFORE
reading the outcome, accumulate old minus new squared error and recompute
both hypotheses. Accept new final prediction only if original alarm and
positive cumulative margin. Model revision occurs in context. No persistent
learning or autonomous syntax. The decoder reconstructs fields on a grid.
The latent is learned but encoder and decoder were jointly trained.
No evidence of semantic exchange between unrelated networks.

| panel, n=512 | surprise alarm | entropy alarm | old RMSE | revised | fixed revised | kernel on active probes |
|---|---:|---:|---:|---:|---:|---:|
| base | 3.52% | 4.30% | .0264 | .0265 | .0271 | .0463 |
| rotated | 77.34% | 1.95% | .1757 | .1063 | .0921 | .0424 |
| dual | 86.33% | 7.23% | .1468 | .0813 | .0834 | .0553 |
| box | 100% | 33.98% | .3044 | .0682 | .0603 | .0977 |

Seed 3. Dual superposes two different contacts. Box is analytical projected
width, not a rendered artwork. Base regression below 5% and all novel panels
improved versus matched old for 3/17/41. Narrow prereg passes. Criticism:
all seeds lose on rotation to fixed revised. Post-alarm verification sometimes
rejects useful alternatives (rotated seed 3 without verification .1036).
Max disagreement can concentrate probes instead of covering missing regions.
Old and new may both be wrong. No independent real media or frontier test.

## Exploratory alternative on fresh panels 6300–6303

Fixed coverage. At each step seed a radial term at largest unexplained
observation and move its center continuously using nearby residuals, optionally
filled from neural predictions. Refit all coefficients, stop at .075 max
observed residual or 8 terms. Basis family and stop rule engineered. Gate
all alternatives on the same surprise alarm. Seed 3.

| family | old | neural | kernel | residual terms alone | neural-guided terms |
|---|---:|---:|---:|---:|---:|
| base | .02619 | .02705 | .02734 | .02737 | .02738 |
| rotated | .16741 | .09341 | .06133 | .06366 | .06366 |
| dual | .13991 | .06768 | .04916 | .05046 | .05137 |
| box | .28393 | .05380 | .04974 | .05403 | .05299 |

Neural guidance does not justify its cost. Kernel fallback is the stronger
reference, with base regression 4.4%. In revision_route only alarmed rows
run kernel regression. Fresh 7300–7303, identical outputs vs eager to 1e-12.
15 alternating repetitions, median ms/512 incl observation handling and
prediction after setup. Base 2.884 to 1.189, rotated 3.030 to 2.584,
dual 3.215 to 2.969, box 2.737 to 2.842 (all alarms, no gain).
No automatic replacement. A unit-circle action contract cannot distinguish
a field f from f+(x²+v²−1)g for arbitrary g. Require non-unit probes and
independent trajectories before claiming causal identification.

## Cost and Pareto check

Earlier four-read policy rechecked with stored seed 3 on new 6900 base panel.
20 timed warm repetitions. Axis heuristic + posterior .370 ms / RMSE .03160,
distilled + posterior .796 ms / .03026, direct neural .630 ms / .04763.
Axis dominates direct on time/accuracy. Direct has a smaller inference
payload. Distilled buys a small accuracy gain, no universal acceleration.
Separate warm table creation median .248 ms over 50 repetitions, both nets
restored from parsed JSON .302 ms once. Excludes file IO, interpreter/import,
precomputed counterfactual generation, scoring. This is force prediction,
not the earlier benchmark including posterior spread. Matrix payloads float64:
likelihood 130560 bytes, predictive 15360, posterior 480/system, policy 6792,
decoder 11280, input history 64, hidden 256. Direct needs neither table in
principle. Benchmark process imports both. Earlier costs in CONTACT-RESULTS.

Revision model 5297 allocated params, 2200 batches
of 96 per seed, .88–.94 seconds incl data. 42376 bytes of weights plus
84752 Adam bytes. Encoder input 256 bytes, latent 512, old field table
23040 and likelihood 130560, kernel table 6144. Three proposal passes
including final revision. Seed-dependent 4.2–5.0 ms/512 base including old
inference and action choice, excluding extra kernel comparator. Approximate
aggregate new Python working set ~80 MiB sampled every 30 ms during full
suite. Shared imports and training allocations included. One CPU BLAS thread.

## Reproduction and P2 handoff

From root with PYTHONPATH=root and single-thread BLAS, UTF-8 stdout, D =
research/genesis/operator-2026-12-17. Use the existing contact.json.

    python -m scripts.revision > revision.json
    python -m scripts.revision_check revision.json D/contact.json > check.json
    python -m scripts.revision_route revision.json > route.json
    python tests/test_revision.py

revision.json stores weights, paired errors, surprise and entropy, initial
bins in INITIAL order and all intervention steps [index,bin,old,new,margin]
including failures. Positive margin favors new. check.json stores example
terms [center_x,center_y,weight] with zero padding. Reconstruct labels via
world(seed,n,kind). Keep evaluation examples out of training. For B1/B2
join future development twin IDs and actual P2 drives to comparable probe
records. Do not fabricate P2 descriptor margins from these force errors.
Tests cover evidence identity, unobserved-bin masking, selective equivalence,
latent decoding and replay of generated terms. Independent review pending.
