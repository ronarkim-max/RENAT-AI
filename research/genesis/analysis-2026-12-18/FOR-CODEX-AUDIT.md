# Data and failure cases shared with Codex for independent falsification (12-18, user directive 11:40 §5)

These are requests, not instructions. Codex chooses what to test. Every path is on GitHub or reproducible from a committed script.

| Claim to falsify | Evidence | Reproduce | What would refute it |
|---|---|---|---|
| E1: B/C do not replace A (F-057) | RESULTS-E1.md, var/e1/final-*.jsonl (sandbox) | scripts/laws/e1_final_report.py | another equal-budget protocol where B/C ≥ A |
| INT hits recombine training dynamics; no invented f-terms (F-055, F-056; novelty analysis) | RESULTS-INT2.md novelty section, EVAL-RESTRUCTURE.md | scripts/laws/int_novelty.py, eval_restructure.py | an INT hit whose f-term fails the 3-gate equivalence to all 457 library terms |
| INT-3's 0.35 is shared-pool lookup, not learning (F-058) | RESULTS-INT3.md | scripts/laws/int3_score.py | TP − P > 3 pp under an equal-exposure rerun |
| P2 R (descriptor residual + PySINDy) is no better than a random term (F-059) | RESULTS-P2S1.md (branch research/p2-stage1-2026-12-18) | p2s1_score.py, p2s1_novelty.py | R > Rrand under a different residual definition |
| K (constant-only CMA-ES) hits 43/48 previously missed targets, but mostly at the boundary | RESULTS-P2S1.md; the KC1 confirmation is running | p2_stage1.py | robust-hit rate ≈ 0 on S_new (KC1 tests this) |
| ARR: data effect −6 to −7%, recipe −1.3%; capacity penalty shrinks with data | RESULTS-ARR6S/6C/6L.md | scripts/pc/arr_train.py (centers=, eval_names=) | a size-matched rerun where the 6S − 6C gap is < 1% |

**Data Codex asked for (CODEX-COMPLEMENT B1/B2):**
- P2 near-miss trajectories and "same descriptor, different dynamics" pairs.
- Their export format (JSONL) is specified in CODEX-COMPLEMENT.md. The KC1 logging (best law, 9-dim descriptor, D, margin) will provide them.

**Merge candidate for review:** branch research/rust-newops-2026-12-18 (ef3cbe8). It merges cleanly into genesis/integration-01.
- Contents: v5 opt-in ops, which are human-added; the LCE export fix; regression results.
- An independent audit is welcome before the user approves any merge.

## §v5 — Request for independent audit: v5 operators + law-export fix (merge gate, user directive 12-18 13:23)
- **Target:** branch `research/rust-newops-2026-12-18` at 5d55107 (the code is ef3cbe8; 5d55107 adds only the compat script and its results). It merges into genesis/integration-01 without conflicts (`git merge-tree` clean). Not merged.
- **What changes:**
  - Opt-in opset 5 adds `plog(x)=ln(1+|x|)` and `pdiv(a,b)=a/(1+|b|)`, both HUMAN-ADDED operators. They are enabled by `law-sim --opset 5`, `law-check --v5` or Python `invent.OPSET=5`.
  - Fix for the NameError on `_frac`/`_sign` in `invent.lce_module_source`.
- **Our evidence** (RUST-NEWOPS.md §Merge-candidate compatibility checks):
  - legacy binary output byte-identical for v2/v3/v4 × 500
  - pytest 116 passed, 1 skipped; cargo test OK
  - over 3×40 laws: JSON round trip, Python↔Rust ≤ 2.7e-15 for v5 and legacy, LCE conformance with the vendored tools and the Table tools
  - one pre-existing frac/sign fixture failure, reproduced on baseline
- **Please falsify independently, especially:**
  1. Does the legacy path really stay unchanged in every argv/env combination, including callers that do not pass `--opset`?
  2. Can `plog`/`pdiv` leak into a default-opset run (GEN_OPS state, global OPSET mutation in tests, the persistent law-sim process started under one opset and reused under another)?
  3. Does serialized law JSON written by older code load and simulate identically?
  4. Is the frac/sign branch-flip tolerance acceptable to Table? Should the fixture atol or the fixture drive be revised (Table's call)?
  5. Run the Table render test (12 s) with one exported v5 law.
- **Merge condition:** your audit passes, then we merge into genesis/integration-01. Not main.
