# INV-4: internalise inverse design into RENAT's own network. Target behaviour → law composition, amortised (pre-registered 12-16 18:31 KST)

## Why (user directive 18:25 §2, §3, §7)
- **The Table session's learned composition** (`genesis/compose.py`, `research/table/compose-2026-12-16`) solves
  15/30 unseen behaviour combinations at 100 simulations, against 5/30 for mutation.
  - Its intelligence lives in a search loop: a boosted-tree forward model over hand-built linearisation features
    ranks 1,500 random compositions per round, and is refitted per wish.
  - Per second it loses to plain mutation (19/30 with 4,000 simulations in less wall time). The cost is the Python
    linearisation of 1,500 candidates per round.
- INV-4 tests whether this capability can be **internalised into a network**: one forward pass proposes
  compositions for the wish directly, without a ranking loop.
  - This is how cost-normalised intelligence would grow, and where RENAT's own weights (not an adapter of an external
    LLM) take over a capability currently held by search.

## Data (exact and independent: the SELF-1 lesson)
- **Parts:** the same 1,061 verified two-state laws (T3v3 memory) as the benchmark.
- **Experience:** random compositions (`compose.random_combo`), each simulated by the oracle (`invent.diagnose`,
  Rust simulator). Accepted ones are labelled with their **measured** categories (hindsight relabelling, SOAR-style).
  - Each training row stores the composition tuple (i, a, j, b, out, scale), which rebuilds the law
    deterministically.
  - A replay audit on 1,000 random rows must show 0 mismatches (stage and categories) before training.
- **Also used** (user §2): the Table handoff's 10,000 rows. Their accepted *train-split compositions* (generator
  "compose") join the experience under the same exclusions, with replay verified.
  - LED-2's experience is about repair, not composition. It is not used here, and is kept for the repair stage that
    may follow a proposal.
- **Excluded from training targets:**
  - (a) the 30 benchmark target combinations (`bench-strict-nocompose-targets.json`);
  - (b) every `law_task.is_eval_combo` combination;
  - (c) the 49 combinations of the T3v3 locked evaluation targets (read only for exclusion, as compose_data does).
  - Rows whose measured combination falls in (a)–(c) are dropped.
  - **The network never sees a benchmark wish or any composition that realises one.**

## Network (own architecture, from scratch)
- Autoregressive over the composition: P(i,a | wish) · P(j,b | wish,i,a) · P(out,scale | wish,i,a,j,b).
- Parts are embedded from their **measured descriptors** plus a learned per-part embedding.
- Trained by negative log-likelihood of the hindsight-relabelled compositions, with combinations weighted
  ∝ 1/√count so that rare behaviours are not drowned out.
- CPU, one session. Size and training time are reported.

## Benchmark (the Table session's strict test, same 30 targets, same 1,061 parts, budget 100 simulations)
- **Arms, all re-run on this machine:**
  - **mutation:** compose.mutation from the 8 nearest remembered laws.
  - **learned_compose:** compose.design with 6,000 warm-up simulations, mix 0.3, refitted per wish. The Table session's
    method.
  - **INV4:** the network samples 2,000 compositions, keeps unique ones, ranks them by log-probability and simulates
    in order. No refit and no linearisation.
  - **INV4-shuf:** INV4 conditioned on another target's wish. Controls for "the wish is used".
  - **mutation-4000:** mutation with 4,000 simulations per target. The per-second reference.
- **Primary criteria (paired over the 30 targets, exact = 6/6 categories):**
  - P1: INV4 > INV4-shuf (sign test, p < 0.05).
  - P2: INV4 > mutation-100 (sign test, p < 0.05).
  - P3 (amortisation): INV4 exact ≥ 0.8 × learned_compose exact, **and** INV4's mean wall time per target ≤ 1/10 of
    learned_compose's. One-time costs (data simulations, training) are reported separately.
- **Reported:**
  - exact hits per second against mutation-4000;
  - generalisation to combinations never in the training targets (every benchmark target, by construction);
  - the number of distinct parts and structures used.
