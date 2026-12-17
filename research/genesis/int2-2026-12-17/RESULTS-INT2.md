# RESULTS (탐색적 실험 / EXPLORATORY): INT-2, SOAR's refinement operator for laws (Kaggle T4, 12-18 00:00–02:08 KST)

**Status: exploratory experiment** (user ruling 12-18 06:46). The final prereg wording was committed after the result, so this is not a confirmatory test. **Against the pre-specified criterion: NOT MET.** SR − S = +2.9 pp against the preregistered +5 pp. Paired sign-flip test with the 5 pp margin:
p = 0.97. Kernel `ronarkim/renat-int2-full` v1; scored with `int1_score.paired`.

**Record note.** The finalisation text of PREREG-INT2.md (epochs 2, all pairs, header FINAL) was written at 23:59,
before the run, but the rename commit 35f123b missed it. It is committed only now, after the result. The decided
values were already in the kernel config pushed at 23:59 (`build_int2.py`, epochs 2, max_pairs/max_refine None).
The primary criterion (SR ≥ S + 5 pp) was unchanged from the draft commit c1362dc.

**Run:** 2.126 T4-h on 1 of 2 visible T4s, Unsloth offline install. FP16 autocast with LoRA in FP32.
- Training: 41,937 examples (25,186 sampling + 16,751 refinement pairs), 2 epochs, 4,537 tok/s, peak 5,986 MiB, no NaN.
- Generation: `unsloth_for_inference`. Sampler: temperature 1.0, top_p 1.0, top_k 20, repetition_penalty 1.1 (generation_config sha256 e558847a…, same file as INT-1).

| arm (dev_new 105 × 5 × 100 executions) | hit rate | combinations hit | parse | valid | new laws among hits |
|---|---|---|---|---|---|
| S, sampling only (joint LoRA) | 0.051 | 14 | 0.918 | 0.562 | 27 / 27 |
| **SR**, 50 sampled then 50 refined (REX parent choice) | **0.080** | 25 | 0.929 | 0.620 | 42 / 42 |
| INT-1 L0 (reference: other run and adapter) | 0.059 | 18 | 0.951 | 0.636 | 31 / 31 |
| E1 A (reference: other system) | 0.229 | 44 | | | |

**Refinement diagnostics:**
- 24,844 refine samples.
- Parent copy rate 0.4%.
- Child valid rate 0.676.
- Child matches more attributes than its parent 3.7% of the time.

**Criterion:**
- Primary: SR − S = +2.86 pp, below the 5 pp margin; p = 0.97. NOT MET.
- Descriptive only (not a criterion): the same test with margin 0 gives p = 0.012. Refinement helps, but by less than the preregistered effect.

**Measured, not primary:**
- Every hit is a law not present in training data.
- S and SR together reached 29 combinations. 8 of them were never reached by any E1 arm and not by INT-1 either:
  - fast/irregular/short/down/down/up
  - fast/irregular/short/up/up/down
  - fast/regular/short/up/up/down
  - moderate/irregular/short/loose/flat/up
  - moderate/regular/medium/down/down/up
  - moderate/regular/medium/up/up/up
  - moderate/regular/short/down/down/down
  - slow/irregular/short/down/down/down
- The LLM path explores a different region of the 6-attribute space from E1's library composition, but it still hits far less often (0.08 vs 0.229).

**Next:** INT-3, test-time hindsight on the target worlds. The user allows the adapter upload (option b) after this result; the file list and sha256 are reported before upload. INT-3 results must state how the evaluation targets were exposed, and must not be read as a same-condition comparison with E1 arm A.

Raw data: `var/int2/full/` (not committed); PC `results\kaggle\renat-int2-full`.

## Target-coverage analysis (zero cost, 12-18 07:00; descriptive, mixed conditions)
- Sets compared: E1 arm A hits on dev_new (dev3, 5 searches), INT-1 (L0+L1) and INT-2 (S+SR). Each ran with different seeds, models and exposure, so this is not a same-condition comparison.

| set | targets hit (of 105) |
|---|---|
| E1 A | 44 |
| INT-1 ∪ INT-2 | 39 (INT-1 24, INT-2 29, overlap 14) |
| A ∩ (INT-1 ∪ INT-2) | 26 |
| only INT, not A | 13 |
| only A, not INT | 18 |
| **union A ∪ INT** | **57** |

- The LLM line adds 13 targets that A did not reach. The union covers 57/105, against A alone at 44.

## Hit-law novelty analysis (zero cost, 12-18 07:15; descriptive only, exploratory status unchanged, verdict unchanged)
- Script: `scripts/laws/int_novelty.py`. Inputs: 128 INT-1+INT-2 hits (111 unique laws, 39 targets) and 25,186 INT-1 training laws.
- Distance: token edit distance on prefix notation; nearest law by prefilter, so an upper bound. `skel` ignores constants. The x0↔x1 mirror counts as the same law.
- **Most hits are near-copies.** Nearest-law median: full 4 tokens, skel 2. Training laws to each other: also 4 and 2, so hits sit inside the training distribution.
- Skel 0 (structure of a training law, only constants or scale changed): 17% (19/111). Skel ≤ 4: 84%.
- One INT-2 SR hit is an x0↔x1 mirror of a training law: a functional copy with different text. This qualifies the earlier "every hit is new".
- Classes, all hits / 17 laws on the 13 INT-only targets: copy 1/0, constant-tweak 18/4, recombination of seen components 31/3, small mutation (skel ≤ 4) 49/6, new structure 12/4.
- **Where the novelty is:** in 109/111 laws, both f0 and f1 come from the 457-term training pool. The readout `out` is unseen in 60/111 (INT-only: 10/17).
- The 12 "new-structure" laws each copy at least one f-term exactly. Only 2/111 (INT-1 L1 and INT-2 S, both on INT-only targets) contain any f-term not in training.
- Constants: 99.2% occur in training; scale values 100%.
- Size and depth: 31.1 nodes and 5.45, against training 31.5 and 5.42. Operator shares are within ±2 pp of training (sign +1.9, sub −1.9).
- Reading: the LLM reaches new targets by re-pairing known dynamics and editing the readout slightly. It does not invent new dynamics.
- The INT-only hits (skel median 3) are not more novel than the other hits.
- Listening set (not committed): `/mnt/user-data/outputs/int-hits-audio/`. 12 hits, one per INT-only target except one, plus 4 nearest-training pairs.
