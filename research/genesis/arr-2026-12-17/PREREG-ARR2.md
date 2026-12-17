# PREREG: ARR-2, explicit return structure (written 12-17 09:45 KST, before any ARR-2 number)

ARR-1 generalises, but its plans repeat about 4× less than real arrangements (lag-4 self-similarity 0.029 vs 0.115).

**Absorbed mechanism:** the pointer-generator / copy mechanism (See et al. 2017; also used for repetition in
symbolic music). For each role, the next-bar distribution is a learned gated mixture:
- the generator softmax (ARR-1 head);
- one-hot copies of the same role's token 1, 2, 4, 8 and 16 bars earlier.

The gates come from the GRU state. Everything else equals ARR-1: data, split, vocabulary, rhythm centres
(recomputed with the same seed), 6 epochs, and a ≤ 1.5 M parameter cap.

**Primary (all three):**
1. Test bits ≤ ARR-1's 3.6654 × 0.98 (≥ 2% better on unseen songs). OOD folk bits ≤ ARR-1's 3.3755.
2. |self-similarity − real| reduced by ≥ 50% vs ARR-1 at both lags 4 and 8 (real 0.115 / 0.071; ARR-1 0.029 / 0.020).
3. Verbatim 8-bar train copy rate ≤ 5%.
