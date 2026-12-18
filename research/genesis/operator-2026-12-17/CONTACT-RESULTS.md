# Interventional twins and amortized design · 2026-12-18

Local prereg 3eb89d, policy 488e23b, Claude 1a3395e CODEX-COMPLEMENT B1/B2.
Self-check, no promotion. Controlled synthetic analogue of descriptor twins.
No P2 holdouts, installations, GPU or production changes. Related implementations
[ABCI](https://github.com/chritoth/active-bayesian-causal-inference) and
[iDAD](https://github.com/desi-ivanova/idad) motivate posterior experimental
design and policy amortization. Also reviewed [sbi](https://github.com/sbi-dev/sbi)
and [PySINDy](https://github.com/dynamicslab/pysindy). Original NumPy adaptation
using Genesis Adam and SciPy Gaussian CDF. No external code or weights copied.
Exact finite mutual information distilled by imitation, no differentiable
simulator requirement. No GP graph search, open symbolic discovery or persistent
test-time learning. Claude already has the isolated sparse identification lane.

## Protocol

Force = gain times positive part of signed parent minus threshold. Parent is
position or velocity. Alternative rotated normal mixes both. Independent resets
with normalized state on a unit circle. Two passive diagonal inputs make
swapping parents observationally identical. Then two interventions selected
from 16 directions. Four scalar readings, squared norm sum 4, four simulation
steps, no model of real reset time, work or sensor latency. Common Gaussian
noise per trial across counterfactual choices, sigma .04, 17 categorical bins.
The offline harness precomputes counterfactual values. Policies consume only
selected bins. Independently sampled gains and thresholds are continuous.
60 discrete hypotheses (4 directions x 5 thresholds x 3 gains). Posterior
updated by likelihood. Teacher maximizes H(outcome) minus posterior average
conditional entropy, targeting all parameters, not just parent or prediction.
Student sees padded 8-value observation/action history. Separate neural decoder
sees that same history. No posterior, labels or learned inter-net semantic
channel at neural inference. Decoder training uses simulated truth and 5
policies on the same 4096 systems. Random baseline uses fixed random actions
across panels. Held-out queries are 32 off-grid directions. Metric is mean
per-device force RMSE. Three fits share panels, not independent replications.

## Preregistered results · 512 systems per panel

| policy with same Bayesian decoder | base parent | base RMSE | power 1.7 parent | power RMSE |
|---|---:|---:|---:|---:|
| fixed | .9297 | .0441 | .7734 | .0537 |
| random | .8672 | .0709 | .7910 | .0646 |
| sign then both axes | .9805 | .0324 | .9238 | .0338 |
| information teacher | .9805 | .0319 | .9238 | .0344 |
| student seed 3 | .9805 | .0312 | .9238 | .0339 |
| student 17 | .9805 | .0314 | .9238 | .0339 |
| student 41 | .9805 | .0314 | .9238 | .0338 |
| swapped histories seed 3 | .7988 | .0855 | .8125 | .0633 |

Fixed comparison passes. Simple axis heuristic ties parent accuracy and is
cheaper. No general superiority. Seed 3 neural policy + neural decoder
.9746/.0475 base and .9355/.0483 power. Neural-only fixed .9277/.0661 and
.7480/.0750. Student with Bayesian decoder parent Brier .0140 and .0485.
Posterior entropy base 2.94, 2.06, .98, .58 nats. On rotation, teacher .2031
loses to fixed .1763. Parent score omitted because both inputs are causal.
Previous timing failures are consistent with low value of adaptation when
observations do not separate competing laws. This is not a controlled
attribution across different tasks.

## Exploratory repair and replication

On fresh rotated systems, narrow active posterior mean predicted SD .0177
despite RMSE .1986. Wrong support can produce confident errors. Expand to
16 normals (240 hypotheses), still a bounded family. Variable orientation
RMSE .1491 to .0589, base regresses .0303 to .0438. See replay.json.
New student trained on 4096 variable-orientation systems. New panels 4100–4103:

| family | narrow info | wide fixed | wide info | wide student seeds 3,17,41 |
|---|---:|---:|---:|---|
| base | .03056 | .04889 | .03996 | .04133 .04209 .04105 |
| power | .03409 | .05682 | .04872 | .05068 .05238 .05041 |
| rotated | .20355 | .07967 | .06987 | .06952 .06931 .06915 |
| variable | .15811 | .07786 | .06096 | .06163 .06124 .06085 |

Variable is now in-distribution. Most gain comes from better support.
Student approximates action selection. No claim of statistical equivalence.
Direction density trades against original-family accuracy. Next test a
hierarchical prior with explicit off-support diagnostics, not automatic
replacement. Distinguish dynamic laws from this reset force measurement.

## Resource accounting

Single CPU BLAS thread. Policy 849 allocated float64 parameters including
dummy regressor, 6792 bytes, decoder 1410 separately. History 64 bytes,
hidden 32 doubles per call, posterior 480 or 1920 bytes per system. Wide
likelihood table 522240 bytes plus predictive table 61440 bytes. Wide
student still needs Bayesian decoding. Policy 1600 dense MACs per action.
1200 batches x128 per fit. First teacher labels .042 s, student .25–.27 s,
decoder preparation and training .37–.46 s. Wide teacher traces .091 s,
seed 3 fit .254 s. Approximate sampled aggregate new Python working sets
80 MiB first suite and 63 MiB wide suite, 30 ms polling including launcher.
15 warm alternating repetitions on 512 variable devices seed 3, median ms:

| method | action choice | full loop including posterior | separate setup |
|---|---:|---:|---:|
| wide teacher | 4.784 | 6.846 | 2.095 |
| student | .445 | 2.657 | 2.020 |

Full loop includes history, posterior and predictive mean/SD. Excludes
synthetic world generation, scoring, training and setup. Setup includes
conditional entropy even for student. No claim about hardware throughput.

## Replay and P2

Run from root with PYTHONPATH=root, one BLAS thread and UTF-8 redirection:

    python -m scripts.contact_design > contact.json
    python -m scripts.contact_open > wide.json
    python -m scripts.contact_replay wide.json > replay.json
    python tests/test_contact_design.py

First exploratory per-device errors reproduced exactly. Tests check diagonal
equivalence, separating interventions, budget, information identity, posterior
normalization and label swap. JSON retains weights, errors, selected best/worst
traces, posterior and hidden arrays for primary active runs. Never train on
selected evaluation examples. For P2 request resettable development twins with
identical descriptors, action bounds and costs. Record twin IDs, action,
observation and noise, divergence before and after probing, failed separations
and out-of-support residuals. Do not use low posterior entropy as novelty proof.
No live integration or independent review yet.
