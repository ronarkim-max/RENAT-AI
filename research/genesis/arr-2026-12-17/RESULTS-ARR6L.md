# RESULTS: ARR-6L, ARR-5 size on 3.9× licence-clean data (Kaggle T4, 12-18 08:30–10:40 KST)

**Verdict: MET.** Primary 1 and 2 pass on the mean and in 3 of 3 seeds. Prereg: PREREG-ARR6.md.
- Kernel renat-arr6l: 2.143 T4-h, FP32 with TF32 off, 1 of 2 visible T4s.
- 7.18 M params; same rhythm centres and the same eval songs as ARR-4.

| seed | test | OOD | gap lag 4 | gap lag 8 | copy | val-selected epoch |
|---|---|---|---|---|---|---|
| 101 | 2.9049 | 2.4786 | −0.0183 | 0.0174 | 0.0009 | 5 |
| 102 | 2.8972 | 2.4905 | −0.0231 | 0.0155 | 0.0003 | 5 |
| 103 | 2.8964 | 2.4651 | −0.0260 | 0.0051 | 0.0037 | 7 |
| **mean** | **2.8995** | **2.4781** | −0.0224 | 0.0127 | 0.0016 | |

## Interaction: data × capacity × recipe (all with the same eval songs and centres; means over 3 seeds)

| size \ data | ARR-1 data (7,088) | ARR-6 data (27,451) | data effect |
|---|---|---|---|
| ARR-4 size, 0.49 M (30 epochs, val-selected) | ARR-6C 3.046 / 2.616 | ARR-6S **2.862 / 2.444** | −6.0% / −6.6% |
| ARR-5 size, 7.2 M (30 epochs, val-selected) | ARR-5 3.123 / 2.667 | ARR-6L 2.900 / 2.478 | −7.1% / −7.1% |
| capacity effect (L vs S) | +2.5% / +1.9% (worse) | +1.3% / +1.4% (worse) | |

- Reference: ARR-4 (6 epochs, last epoch) scored 3.087 / 2.657.
- The recipe effect (30 epochs + validation selection) at small size is −1.3% / −1.5% (ARR-6C).

**Reading (descriptive):**
- **Data helps both sizes by similar amounts:** −6 to −7%. More data helps.
- **The larger model is still worse at 3.9× data, but the gap is narrowing:**
  - its penalty shrinks from about 2.5% to about 1.3%;
  - its validation minimum still comes early, at epochs 5–7 (ARR-6S: 17–24).
  This fits data-limited scaling: the 7.2 M model would need much more data than 27k songs.
- **Best configuration so far: ARR-6S** (small model, more data).
- These are bits, not listening quality. ART-EVAL.md explains why bits gains need a separate listening test (class 6).
- Not generalised to other lines; see SAME-SIZE-GAINS.md.
