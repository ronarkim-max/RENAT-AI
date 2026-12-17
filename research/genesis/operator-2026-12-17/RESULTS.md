# Response operator · 2026-12-18 · development only

Policy main 488e23b, Claude 630b98d, fork 0353a45, prereg 2ffb3fe.
E1/INT failures motivate continuous forward prediction before policy transfer.
No archive, locked task, generator promotion or production integration. This experiment
does not resolve archive reachability. Claude can supply paired calibration traces
and held-out action trajectories to encode/respond if the channel is causal and
has a known reset state. Test on unseen law families before considering adoption.

## Preregistered model

Median per-device relative L2 on motion (128 independent devices shared across
training seeds, lower better). All three meet the narrow gate. All lose to
the 8-coefficient polynomial (0.03389). Reject superiority to strong baseline.

| seed | operator | int8 restored | flat | shuffled | interpolation |
|---|---:|---:|---:|---:|---:|
|3|.10219|.10260|1.02377|1.40294|.16935|
|17|.03466|.03482|1.03875|1.41631|.16935|
|41|.03598|.03598|1.08261|1.41969|.16935|

164 allocated parameters including inactive biases, 132 active vs 461 flat.
132 signed bytes plus four scales before JSON overhead. Float64 inference,
64 floating values per device code. Equal updates, unequal compute. CPU update
time 0.82–0.91 s vs 0.22–0.26 s per seed, excludes data and evaluation.
Two runs identical excluding timings including quantized checkpoint hashes.
Channel swaps demonstrate dependence, not semantic transfer. The additive
lag sum has identically zero mixed differences across distinct input times.
Post-filter saturation generally has nonzero mixed differences. Width alone
cannot fix this. Reversed error .337–.384 vs linear .322.

## Exploratory repair

Two fixed tanh feature banks before/after convolution with least-squares
readouts (8+8 weights), one contrast threshold selected on calibration error.
No device ID or simulator at inference. First trial reused seed 714 for reverse
training, overlapping the original counterexample. Discarded. Final training
710/900, calibration 901/902, fresh evaluation 960–963, 256 per panel.
Extra reverse training (384 devices) and calibration (192) mean no zero-shot
claim. Matched dual polynomial has its own threshold and same data.
Fit including both controls and calibration ~0.27 CPU wall seconds, single thread.
Both branches computed. No deployment speed or peak memory claim.

| panel | linear | single polynomial | paired polynomial | mix | mix p90 |
|---|---:|---:|---:|---:|---:|
|same|.30160|.01544|.01567|.01362|.0525|
|motion|.44219|.03357|.03391|.03036|.0751|
|atan|.23922|.01396|.01490|.01285|.1054|
|reverse|.33181|.38864|.15765|.15433|.4039|

Most reverse gain is shared by polynomial routing. Small median differences
are exploratory. Reverse paired polynomial p90 .4006 beats mix. On atan 40/256
go to the post path and single polynomial p90 .0276 beats mix substantially.
Two isolated impulses cannot identify arbitrary interactions (add a product
of two adjacent inputs and both probes remain unchanged). Next compare a
paired-pulse intervention at equal probe budget against soft routing.
System search, actual art, cross-media transfer and frontier comparisons unmeasured.

## Reproduce from repository root

Use versions recorded in results.json, CPU, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
Run python tests/test_response_operator.py with repository root on PYTHONPATH,
python -m scripts.response_study NEW_DIRECTORY and python -m scripts.response_mix
(stdout JSON). Compare excluding timings. Seeds, individual errors, calibration
hashes and quantized research checkpoints accompany this report. Self-check only.
