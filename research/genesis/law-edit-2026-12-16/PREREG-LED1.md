# LED-1: a learned, observation-conditioned edit policy for laws of change, tested on real model failures (pre-registered 12-16 ~15:50 KST)

## Why this domain and this test
- **The same structural-reasoning question as SYN-4, outside audio** (user directives 14:01 and 15:41). The laws
  domain is Table's laws of change: dynamical systems that drive visuals, physics and sound. It has an executable oracle
  (`invent.diagnose`), a behaviour description in 6 categories, and a fast Rust simulator (about 1 k laws/s).
- **It is where co-creation failed:** in V2-IMPL-85, 6 law candidates from the model failed the oracle and only numeric
  search produced a valid law.
- **The existing repair** (`genesis/repair.py`) tries random local edits with a fixed prior (scale 15%, f[i] inner
  30%, f[i] gains 15%, output map 40%) and keeps the best. Its edit choice never looks at the observation.
- **What LED-1 tests:** can a small network that reads the observation (oracle stage, steerability, current categories
  vs target categories, law structure) tell where to edit, so that repair succeeds more often at the same simulation
  budget?
- **Prior failures not to repeat** (`fc/traj-2026-12-11`): SFT on the model's own small trajectory data mode-collapsed
  (S1, S2). Here the LLM is not fine-tuned. A separate small policy is trained on synthetic corruption pairs only, and
  the number of distinct final laws is a required metric.

## Data (no test leakage)
- **Training:** synthetic laws from `invent.random_law`, only those the oracle accepts.
  - Corruption: one `repair._edit` (the kind is recorded), then the observation is computed. The target is the
    categories of the original law. Pairs whose corruption leaves stage and categories unchanged are dropped.
  - Split by **skeleton hash** (constants removed) of the original law: about 20% of skeletons are held out for the
    localisation check.
- **Realistic test (never used in training):** the 313 first attempts of the T3 model (temperature 0.8) recorded in
  `fc/traj-2026-12-11/data/experience.jsonl`, each with its target category family. These are real model failures
  (dead 136, not_steerable 77, passthrough 59, accepted but off-target 41).

## Arms (repair with the same step structure as repair.py: `tries` candidates per step, at most 3 steps; candidates
scored by (oracle stage, category match))
- **RAND:** repair.py's fixed edit-kind prior.
- **LED:** edit kinds sampled from the policy's distribution, re-predicted from each step's observation.
- **LED-shuf:** the policy's distribution computed from another episode's observation. This controls for "the
  observation is used".
- **Budgets:** tries = 20 (60 simulations) and tries = 60 (180, the repair.py setting). 2 seeds per episode.

## Criteria (primary: tries = 20)
- **Full success:** accepted **and** all 6 target categories matched.
- LED > RAND by a paired sign test over episode-seeds, p < 0.01, **and** LED > LED-shuf with p < 0.01.
- **Diversity guard:** the number of distinct final laws among full successes for LED must be at least 0.8× RAND's.
- **Reported:** acceptance rate, mean category match, simulations to first full success, the localisation accuracy
  of the held-out skeletons against the prior, and the policy's size and CPU latency.
