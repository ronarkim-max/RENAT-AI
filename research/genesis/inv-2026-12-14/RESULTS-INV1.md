# INV-1 results (12-14 12:30): Faust program synthesis vs Table-primitive patches — rejected by a hair under the pre-registered thresholds

| Condition (2,000 renders each) | Occupied cells / 288 | Cells Table primitives never reach | Seconds per render |
|---|---|---|---|
| (c) Table-primitive random patches | 128 | — | ≈ 0.8 (render_fast) |
| (b) Faust random | 159 | 46 | ≈ 0.17 |
| **(a) Faust QD (MAP-Elites)** | **190** | **70** | ≈ 0.17 |
| Union (a ∪ c) | 198 | | |

- **Pre-registered verdict: rejected on both counts, by narrow margins.**
  - Expressive range 190/128 = **1.48×** (threshold 1.5×).
  - Search contribution 190/159 = **1.19×** (threshold 1.2×).
- Facts that stand:
  1. Programs reach **70 cells** (24% of the grid) that 2,000 primitive patches never reached.
  2. A render is about **4.7× cheaper**.
  3. This is with the arithmetic-only subset. The standard library's sin/tan/exp-based oscillators, filters and reverbs are not used yet.
- Bottleneck:
  - Table's Faust kernels have no math imports (an issue to pass to the Table team).
  - When that is fixed, stdfaust's whole library (physical models `pm.*`, reverbs `re.*`, filters `fi.*`) becomes reachable. Then re-run the same pre-registration.
- Separate axis: quality and aesthetics are not measured (expressive range only).
