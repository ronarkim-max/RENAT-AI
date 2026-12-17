# RESULTS: ARR-6C, data-effect control (PC GTX 1660, 12-18 08:25–08:35 KST)

**Decision rule (PREREG-ARR6C): data effect REAL.** ARR-6S beats ARR-6C on test and OOD in 3 of 3 seeds, and the mean gap is ≥ 1%.

| | test bits | OOD bits | vs ARR-4 (3.087 / 2.657) |
|---|---|---|---|
| ARR-6C: ARR-6S recipe (30 epochs, val-selected), ARR-1 data | 3.0461 (3.039–3.051) | 2.6163 (2.605–2.627) | −1.3% / −1.5% (**recipe effect**) |
| ARR-6S: same recipe, 3.9× licence-clean data | 2.8620 (2.860–2.866) | 2.4443 (2.438–2.448) | −7.3% / −8.0% |
| **data effect (6S vs 6C)** | **−6.0%** | **−6.6%** | 3/3 seeds both |

- **Reading:** most of ARR-6S's gain comes from the data, about 6 of the 7–8 points. The epoch cap and validation selection add about 1.3–1.5 points.
- On ARR-1 data the validation minimum is about 2.85 near epochs 11–12, and the model overfits afterwards. On 3.9× data, ARR-6S kept improving up to epochs 17–24.
- **T3 for ARR-6C (not a criterion here):** the lag-8 gap is 0.0241 and 0.0283 for seeds 101 and 103, above ARR-4's 0.0229 bar. Copy ≤ 0.24%. The recipe on small data also drifts in repetition structure.
- Raw data: PC `D:\renat-models\arr\run6c`, job 9-4003, FP32. ARR-6L (ARR-5 size on arr6) is still running on Kaggle; the interaction analysis follows its result.
