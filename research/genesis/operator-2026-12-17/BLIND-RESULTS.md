# Hidden constraints and controllable motion · 2026-12-18

**Design review request for GPT, Gemini and Claude**. Keep exact Genesis
execution for final selection, legal bounds and novelty checks. Evaluate
input-sensitive preview scheduling only where approximate ranking is explicitly
allowed. Keep selective paired probes as an optional simulation experiment
for unknown vector fields. Reject mandatory neural routing. No runtime or
architecture change. Roll back by omitting these standalone scripts.
Main 488e23b, Claude 1a3395e (P2 installation + complement memo, no new P2
twin data located). Independent self-check. No locked access or P2 execution.

## Hidden damping · prereg 7452c5b

Use unmodified sixth-round graph seed 3 and compiled cross-task prior.
Blind predictors receive exact state derivatives at 24 resets, with 8 more
for paired slopes. No law identifiers, expressions or true damping parameters
in fit or forecast. Metadata read only afterwards for diagnostics. A law is
not an independent training sample for every time tick. Fresh 64 two-state
random_law systems, one common changing drive, 600 ticks. 43 left the cube.
Median / p90 state RMSE and count of dead forecasts (nonfinite or >1e6,
penalty 1e6). Direct reuse of installed SciPy 1.18.1 RBFInterpolator, thin
plate spline with affine tail, smoothing .001, versus polynomial/RBF and
prior/RBF models. SciPy evaluates all output heads before diagonal selection.

| model | raw | local continuation | paired continuation |
|---|---|---|---|
| polynomial | .3677 / 1e6 / 18 | .1929 / 4.512 / 0 | .1342 / .7576 / 0 |
| learned prior | 1.1047 / 1e6 / 14 | .4244 / 4.3363 / 0 | .1453 / .8669 / 0 |
| SciPy | .3113 / 127.18 / 4 | .2418 / 4.5679 / 0 | .1634 / .7845 / 0 |

Both quantiles improved for each (narrow prereg pass). For local use a
linear fit to the 24 probes. For paired average two signed secant slopes
between radii 2 and 6 on each axis. Mean absolute damping error 1.965 vs
.119, nonpositive estimates 20/128 vs 0. Input squared norms 21.04 vs 160
additional. This changes both count and radius. Do not claim equal energy.
Forecast uses f(clip(x)) minus positive rate times excess. Positivity and
diagonal form are assumptions. Bounded neural or spline response on the
compact cube and clipped rates in [.05,1/dt] bound the surrogate, not the
unknown system. Both methods remove escapes to infinity. Test counterexample
−x and −x+2 max(x−6,0) agree on every reset yet have opposite drift at 14.
Do not extrapolate these interventions to physical hardware.

Raw/local/paired forecast times in blind.json. Paired polynomial 48 ms,
neural 134 ms, SciPy 38 ms for batch; Python reference 859 ms. Separate
artifact loading 3.7 ms, local sampling 1.46 ms and extra probes 1.99 ms.
Reference uses per-law Python loops, so no optimized deployment speed claim.
~78 MiB sampled Python working set incl launcher for blind suite, single
BLAS thread. No training, GPU, installation or external weight upload.

## State motion selection · exploratory

48 separate laws, six 300-tick nonmusical controls, fixed 2D target path.
Each state coordinate is measured outside the cube only on first demand
using four probes. Simulation cache matched eager predictions to 1e-12.
Polynomial 55/96 axes, neural 59/96, spline 54/96. Saves 39–44% of extra
measurements, slower on this CPU. Spline 149 ms lazy vs 86 ms eager forecast
excluding upfront probe acquisition. Only 23/48 tasks had cost span >1e-4.
21 have no input dependency in derivatives (9 of those still read input
directly in output), 4 have syntactic paths but no observed cost difference.
Local vs paired exact choices: polynomial 16/23 vs 16/23, neural 16/23 vs
15/23, spline 16/23 vs 16/23. Better state prediction does not imply better
creative decisions. Do not conflate this state test with the output task.

## Known laws · prereg 98a6312 and stress

Reuse invent.ev on actual output expressions. 12 parallel controls and
two fixed scalar envelopes per law. Compare candidate choices with exact
dt=.01 for 600 ticks. Coarse integration decimates BOTH control and target,
changes dt, and scores fewer ticks. Regret is additional exact cost divided
by candidate cost span. Targets test controllability, not aesthetics.

Smooth inputs (96 laws, 138 informative tasks of 192): stride 4 agreed
138/138, stride 8 agreed 136/138, disagreement/margin retry 138/138.
Exploratory impulses and irregular controls (new 96 laws, 128 informative):
stride 4 agreed 44/128, stride 8 agreed 18/128, retry 123/128. Worst retry
regret .409. Strides can miss the same event. Retry total 1.99 s vs exact
1.94 s. Insufficient for final use.

Paired follow-up on another 64 laws (same laws for three conditions).
Reject stride 4 if any within-block input range >.08. Entire batch uses
one stride. 78 informative tasks per condition. Smooth: 77/78, worst
regret .000898, 321 ms vs 1334 ms exact. Stress: exact route prevents 53
wrong choices. Single jump: full execution unnecessary in hindsight.
route7.json measures both paths separately, excludes gate cost. Full fallback
matches by construction. No general guarantee for fast internal dynamics.

## Integration boundaries

P2 development proposals can use reset domains, command bandwidth, presence
of a direct output path, actual output divergence and exact regret as separate
fields. Never infer unreachable output solely from state invariance. No new
law primitives, autonomous proof, learned cross-network semantics, real
artwork preference or frontier superiority established.

Reviewed [OpenFIM](https://github.com/FIM4Science/OpenFIM) pretrained-model
availability, [deepSI](https://github.com/MaartenSchoukens/deepSI) and
[OnsagerNet JAX](https://github.com/MLDS-NUS/onsagernet-jax). No verified
drop-in checkpoint for this exact state/control contract and CPU environment.
No external neural weights run. Reused the SciPy implementation directly
[API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html).

Reproduce from root, PYTHONPATH=root, UTF-8 stdout, single BLAS thread:
    python -m scripts.blind_transfer > blind.json
    python -m scripts.motion_select > motion.json
    python -m scripts.output_check > output.json
    python -m scripts.output_check --stress > stress.json
    python -m scripts.output_route > route7.json
    python tests/test_blind_transfer.py

Artifacts store per-law failures/choices or errors, generation seeds in code.
Four tests include exact output parity with invent.simulate and observational
nonidentifiability. Independent replication and hardware tests outstanding.
