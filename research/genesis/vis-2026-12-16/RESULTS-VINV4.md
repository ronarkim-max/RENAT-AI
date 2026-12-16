# VIS-INV-4 results (12-17 00:40 KST): withheld-operator transfer. The primary criterion is met, but it is a weak control; the full picture is mixed

Prereg: `PREREG-VINV4.md` (00:28). Script: `scripts/vis/vinv4.py`. Data: `vinv4.json`.
- **Test:** 5,000 held-out visual compositions per withheld operator, 3 seeds.

| condition | real | shuf | vis-only |
|---|---|---|---|
| REG, op a / b | 0.780 / 0.780 | 0.620 / 0.617 | 0.436 / 0.449 |
| REG, op add / sub / mul / max | 0.673 / 0.697 / 0.641 / 0.654 | 0.529 / 0.491 / 0.539 / 0.458 | 0.613 / 0.543 / 0.581 / 0.638 |
| **REG mean** | **0.704** | 0.542 | 0.543 |
| RATE, op a / b | 0.450 / 0.407 | 0.232 / 0.225 | 0.564 / 0.534 |
| RATE, op add / sub / mul / max | 0.319 / 0.273 / 0.261 / 0.262 | 0.087 / 0.087 / 0.109 / 0.069 | 0.800 / 0.733 / 0.821 / 0.807 |
| **RATE mean** | 0.329 | 0.135 | **0.710** |

- **Pre-registered primary: met.**
  - Real beats shuf per composition 41,698:10,076 (p ≈ 0).
  - Real ≥ shuf in 12 of 12 conditions.
- **The real reading** (the shuffled control turned out weak: noisy law labels mixed into the same expert actively
  corrupt it, especially for RATE):
  - **REG: positive cross-media transfer.**
    - Real beats vis-only in 6 of 6 withheld operators (mean 0.704 vs 0.543), and in 16 of 18 operator × seed cells.
    - The gain is largest for a/b (+0.26 to +0.37), where the visual data never showed that the output simply passes a
      part's relation through. The law medium taught it.
    - It is small or nil for max/mul in some seeds.
  - **RATE: strong negative transfer.**
    - Real scores **below** vis-only in 6 of 6 (0.329 vs 0.710).
    - The law relation "pace" (peak frequency of a time series) does not behave like visual "scale" (spatial
      frequency) under these operators. The correspondence the agent supplied is wrong for RATE, and forcing it
      harms.
- **Conclusion:**
  - Knowledge *can* cross media when the relation is genuinely shared (regularity: entropy ↔ autocorrelation).
  - It actively misleads when the correspondence is only nominal (pace ↔ scale).
  - The open problem is therefore not "share more"; it is **learning which relations correspond**, instead of an
    agent asserting it.
  - A tested next step: gate the transfer per relation by agreement on the operators *both* media have seen, a
    learned alignment check. That is the cross-media analogue of LABC's contrast between relational structures.
