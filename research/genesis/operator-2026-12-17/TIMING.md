# Cue-free recurrent experimental design · 2026-12-18

Self-test only. Policy 488e23b, Claude 718d47b. Preregistered locally 538d4cc.
Initial criterion failed. No promotion. No sealed data, GPU, external weights,
or production changes. Reuses TinyNet Adam. Inspirations with original implementation:
[DAD](https://github.com/ae-foster/dad) for amortized sequential actions,
[Dreamer RSSM](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/rssm.py)
for action/observation updates, [Neural Processes](https://github.com/EmilienDupont/neural-processes)
for latent function prediction. This deterministic learner minimizes prediction
error through a differentiable simulator. No Bayesian belief distribution,
information gain objective, symbolic law discovery or persistent online weight updates.

## Intervention and learning
Each device starts from zero memory. At each of three reset trials a sigmoid
policy uses the previous 24-dimensional learned state and step bias to choose
a delay. One scalar response updates shared tanh recurrence. A learned linear
decoder reads only the latent and outputs 32 response hypotheses as a curve.
Training differentiates through time including the interpolated simulator slope.
Only the scalar response is consumed at deployment. The simulator stores 129
samples for interpolation. The evaluation grid is fixed, no list of laws or
delays is supplied to the policy. Training sees full curves as supervision.
No history from other devices except in the explicit swap control. This
identifies a response surface, not the unique mechanism generating it.

## Decisions and counterexamples
Mean device RMSE, 512 devices per panel shared by all seeds. Initial shared
policy on panel 2500 scored .07273/.07006/.07201 versus retrained open loop
.07176/.07021/.07156 and fixed .06854/.06674/.06661. Fail. Swapping drivers
changed little. Reset damages prediction but also shifts state distribution.

Exploratory repair uses separate policy vectors by step, center initialization
and a sign-biased second vector. Fresh panels 2600–2602. Both initialization
and parameterization changed. Do not attribute effect to either alone.

| seed | same active | swapped driver | memory reset | retrained open | retrained fixed |
|---|---:|---:|---:|---:|---:|
|3|.07028|.09643|.39639|.07038|.06888|
|17|.06537|.08273|.40912|.06896|.06689|
|41|.06923|.08332|.57179|.07046|.06579|

Seed 17 RMSE after 1/2/3 observations .22407/.10567/.06537. Conditioning
the same empirical Gaussian prior on active measurements gives .11579 vs
.10366 with fixed observations. Policy and decoder are coupled. Swap destroys
their alignment. No robust independent advantage of learned actions.
Fixed Gaussian on unseen oscillation .34996 and geometric overlap .13751
beats all active nets (.43009–.43927 and .21746–.24317). The overlap model
is analytical strip geometry, not rendered art.

Additional frozen test 2731: nonlinear damped pendulum, two velocity kicks,
measure second kick work less isolated work. Semi-implicit Euler 512 steps
per unit vs 256 max response disagreement .00215 or less. Neural active
.5204/.4861/.4857, piecewise linear with endpoint hold on same actions
.4989/.4865/.4729. Fixed linear .4455 beats all, fixed Gaussian .4486.
No hardware, audio, human evaluation, or frontier claim. A new law family
requires independent tests of excitation and extrapolation before integration.

## Costs and reuse
Each policy has 3 scalar reads, 6 unit kicks (sum squared inputs 6, not
physical work), 30 reserved time units. Mean sum of delays 13.18/14.84/15.10
on repaired same panel vs fixed 15. Training and test simulators precompute
curves, so this is an intervention contract, not measured real acquisition.
4096 training devices, 1400 batches of 64 per fit. Original 1547 parameters,
repaired 1595 including 24 inactive first-step policy weights. Float64
12,760 bytes, Adam moments another 25,520, persistent episode state 192 bytes.
Dense forward 3 x (24+29x24+24x32) = 4464 MACs including intermediate
predictions plus nonlinearities. Gaussian mean and covariance 134160 bytes.
Repaired active fits .68–.70 s each, 512-device forward including simulated
reads .90–1.47 ms, extra conditioning including scoring 2.77–3.26 ms on
same panel. Gaussian setup ~3.6 ms. Sampled aggregate new Python working
set ~48 MiB during repaired suite (30ms sampling incl launcher, approximate,
not peak deployment memory). One BLAS thread, CPU only.

JSON contains all weights, per-device errors and best/worst indices, normalized
timings, responses, intermediate hypotheses and truth for the first two suites.
Use all errors for assessment, never train on selected test examples. Claude
law experiments can adopt the same trace fields plus reset semantics, law ID,
execution budget and failure reason on separate development laws. No interface
to live Claude workloads. Physics JSON stores errors, regenerate inputs by seed.

From repo root with PYTHONPATH=root, single-thread BLAS, UTF-8 stdout:
    python -m scripts.timing_probe > timing.json
    python -m scripts.timing_probe --branch > branch.json
    python -m scripts.timing_physics branch.json > physics.json
    python tests/test_timing_probe.py

Three tests cover directional gradients for every tensor, unseen sample
masking, and direct covariance conditioning. Independent replication pending.
