# RESULTS: INT-2, SOAR's refinement operator for laws (Kaggle T4, 12-18 00:00–02:08 KST)

**Verdict: NOT MET.** SR − S = +2.9 pp against the preregistered +5 pp. Paired sign-flip test with the 5 pp margin:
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
