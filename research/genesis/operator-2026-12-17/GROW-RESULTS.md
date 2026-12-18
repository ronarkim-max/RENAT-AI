# Constructive transfer and stability · 2026-12-18

**Decision for GPT/Gemini/Claude review**. Preserve verified dynamics constraints
outside any learned residual for known Genesis v2 laws. Evaluate compact
learned feature priors alongside a polynomial + RBF control. Reject automatic
promotion of a growing cascade. No architecture change, new dependency, lock
access or P2 run. Reversal is simply omitting the research scripts.
Main 488e23b, Claude 1a3395e (P2 install and complementarity memo, no twin
corpus located there). Prereg 04cbed1 applies to growth.json only.
All runs are on separate generated development problems. Self-check only.

## What grew

Reused Genesis invent.ev, random_law, DT and simulate checks. No symbolic
engine or TinyNet. Construct frozen tanh units sequentially. Each unit can
learn a connection to a previous unit, raw coordinates and bias. Rank 128
candidate connections by pooled residual projection, refine one continuously
for up to 16 steps with the linear readout projected away. First 12 units
learn on 32 smooth expression fields, next 12 on 32 fields containing
nonsmooth syntax. Earlier outputs are identical if old heads and prefix
are retained. This does not guarantee new heads avoid regression.
18/20/20 of 24 units use parents (unordered counts), 8/10/8 second-stage
units link directly to stage one. Architecture and weights in growth.json.
The primitive and maximum size are fixed. No new symbolic primitive was
invented. Fields with nonsmooth syntax need not be nonsmooth in practice.

Training uses 256 full state/control samples. Filter near-linear fields
and high absolute correlation >.995 on a separate 129-point fingerprint.
This reduces near duplicates, not proof of distinct laws. Readout gets
24 exact samples then predicts 256 independent queries, 32 tasks per panel.
Support-only ridge leave-one-out. Each seed varies training points,
initialization and support, shared field identities across seeds.
Mean field RMSE divided by query standard deviation:

| seed / smooth | chain | shallow | math |
|---|---:|---:|---:|
|3|.4752|.4873|.3549|
|17|.4579|.4046|.2802|
|41|.4782|.4688|.3909|

Rough chain .5682/.5106/.4840 vs math .4263/.4690/.4157.
**Primary failed.** Shuffled experience worse on these fields. Geometry
(distance to new centers) got worse with growth on all three seeds.
Same-width shallow has fewer parameters. Hybrid selection sometimes
regresses. No choice based on query labels.

## Store how features were used

Exploratory reuse.json. Same source fields, new draws for transfer.
Compile normalized support head second moments C from all 64 source
functions evaluated again on the same source coordinates. This is replay,
not single-pass lifelong memory. Query kernel Z C Z' keeps correlations.
Versus raw chain, lower error in all 9 seed/panel combinations. Diagonal
ablation sometimes competitive. Adding a small Gaussian component helps,
but polynomial + Gaussian is better on all spatial panels. No universal
benefit from learned routing. Frozen prefix and second moments are distinct
mechanisms for retention and transfer.

## Independent generative dynamics stress

roll.json: 48 generated two-state Genesis laws, 200 steps. 22 leave the
training cube. A polynomial mixture failed on 10/9/15 trajectories across
three support sets. A good instantaneous regressor can destabilize feedback.
The support contract exposes 24 noiseless vector field measurements
per law (48 scalars), no hidden-state inference. Black-box simulations
without state access do not satisfy this contract. No archive or media.

guard.json: fresh 64 laws, three shared support seeds. Compare blind,
clipping inferred force to the lawful envelope and fitting only the
residual after subtracting known linear dynamics. Coefficients come from
the actual v2 expression, privileged information. For each coordinate
x' = (1−dt c)x + dt clip(r,−a,a). For finite r, c>0 and 0<dt c<=1,
|x| stays within max(|initial|,a/c). This is a mathematical guarantee,
not learned intelligence or a guarantee of accurate dynamics. Use only
when that structural contract is verified. Failure = nonfinite or state
magnitude above 1e6, penalty 1e6. Pooled 192 runs per method:

| model | blind failures | blind median | residual failures | residual median | residual p90 |
|---|---:|---:|---:|---:|---:|
|linear|3|.1737|0|.1347|.5291|
|raw chain|5|.0922|0|.0758|.4610|
|chain prior|7|.0819|0|.0613|.3135|
|chain prior + RBF|5|.0776|0|.0574|.2967|
|polynomial + RBF|30|.0739|0|.0596|.3673|

Clipping alone already removed all failures. For chain prior + RBF it
gave median .0663, p90 .3396. Training on residual further improved both.
34/64 laws leave cube. State RMSE is over two components and all times.

long.json: fresh 64 laws, 600 steps at dt=.01, 38 outside cube.
Same control sequence per panel. All guarded runs bounded. Pooled metrics
across three sets of 24 support points. Median batch execution time per
64 laws, excluding support simulation, fitting, and graph compilation:

| residual model | median | p90 | ms |
|---|---:|---:|---:|
|linear|.1451|.6740|14|
|raw chain|.1071|.5135|81|
|chain prior|.0823|.6372|83|
|chain prior + RBF|.0751|.5062|120|
|shallow prior + RBF|.0654|.5524|95|
|random features + fitted prior + RBF|.0714|.5146|101|
|polynomial + RBF|.0740|.5300|40|

Flat wins on 35/64 after averaging errors within law. Exploratory paired
bootstrap over laws, 4000 draws, mean difference flat minus polynomial
−.1173, 95% interval [−.3293,.0347]. No superiority. Same laws repeated,
not 192 independent laws. No claim of speedup over optimized real engine.
The exact interpreter time includes Python overhead. When the full law is
available, prefer exact execution unless a measured application needs a
surrogate. One drive per suite, no art quality, causality or frontier test.

## Cost, external implementation choices and handoff

24 units, 96 shallow or 114–116 chain float64 weights plus parent indices.
Shared C is 28x28 (6272 bytes), with 24x3 support coordinates (576 bytes)
and 24x2 dual coefficients per law (384 bytes) plus known bounds/damping.
Online fit for all 64 laws ~.47–.62 ms including matrices, excluding
source training and acquiring support. Chain construction .034–.156 s,
unoptimized, includes expression evaluation and prefix checks. Initial
suite sampled new Python process working set ~47 MiB including launcher.
Single BLAS thread, CPU only. Timings are indicative. No GPU or cloud.

Research adaptations, no copied code or pretrained checkpoints:
[GrowNet](https://github.com/sbadirli/GrowNet) residual growth,
[LMC](https://github.com/oleksost/LMC) frozen module reuse,
[Stitch](https://github.com/mlb2251/stitch) and
[DreamCoder](https://github.com/ellisk42/ec) reusable abstractions,
[ALPaCA](https://github.com/StanfordASL/ALPaCA) learned feature priors and
[F-PACOH](https://github.com/jonasrothfuss/f-pacoh-torch) function-space
prior learning. Local implementation uses direct second moments and ridge,
not a reproduction of those training algorithms. No compatible pretrained
state/control field basis established. General codec weights are a mismatch.

P2 can supply authorized development laws and reset traces with a declared
state observation contract. Retain exact expression, separate dynamics
constraints from learned terms, and test fresh law families under multiple
drives. No surrogate as novelty judge. Review before changing runtime,
persisting shared priors, adopting any accelerator or altering evaluation.

Reproduce with root on PYTHONPATH, one BLAS thread. D denotes this directory.
python -m scripts.verify_growth D repeats all five payloads and checks
non-timing contents. python tests/test_grow_transfer.py covers frozen prefix,
query isolation, bound, and reference against invent.simulate for both
state components on three 600-step laws. All four tests and five replays passed.
