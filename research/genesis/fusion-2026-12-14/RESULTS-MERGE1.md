# MERGE-1 results (in progress): λ selection done, confirmation queued (12-14 20:30)

## Selection (non-locked indicators only: original 180 edit items + general_v2)
| λ (LoRA alpha scale) | Edit success / 180 | Mean normalized gain | general_v2 |
|---|---|---|---|
| 0 (Gemma base) | 4 | −0.183 | 0.933 |
| **0.5** | **19** | 0.397 | **0.933** (no drop) |
| 0.75 | 17 | 0.785 | 0.925 |
| 1.0 (WM-3b as is) | 16 | 0.908 | 0.925 |

- Rule: the largest λ with general_v2 drop ≤ 1 point (all three qualify), and among those the most edit successes → **λ = 0.5 chosen.**
- Interpretation: halving the scale keeps or improves edit success (19 vs 16) and fully restores general_v2. Consistent with the Task Arithmetic λ=0.5 finding from the absorbed paper. Gain magnitude shrinks (0.91 → 0.40): smaller changes that still clear the threshold more often.
- **Confirmation (single run, PC jobs 4800a–d, after FUSION-1 R training):** λ=0.5 on the holdout (8000–8029) and locked V2 T. The final verdict follows the prereg criteria.
