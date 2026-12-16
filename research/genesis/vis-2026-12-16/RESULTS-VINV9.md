# VIS-INV-9 results (12-17 02:15 KST): the prospective edge test is met (10/12), but a simpler rule explains it better

Prereg: `PREREG-VINV9.md` (02:05). Data: `vinv9.json`.

| relation | op a | op b | add | sub | mul | max |
|---|---|---|---|---|---|---|
| REG (predicted: none positive) | **+0.22** ✗ | **+0.24** ✗ | −0.24 ✓ | −0.16 ✓ | −0.11 ✓ | −0.15 ✓ |
| RATE (predicted: a, b positive) | +0.07 ✓ | +0.03 ✓ | −0.25 ✓ | −0.24 ✓ | −0.30 ✓ | −0.31 ✓ |

- **Primary** (at least 10 of 12 sign predictions right): **10 of 12. Met.**
- **Honest qualification:** the rule "pass-through operators (a, b) transfer, combining operators do not" is right in
  **12 of 12** here, and it matches VIS-INV-7's cells too. It beats the gate.
  - The gate's real contribution in this test is small: its two misses are exactly the pass-through cells of a
    relation it judged unshared.
  - Across VIS-INV-4/6/7/9, the robust finding is:
    1. **pass-through knowledge** ("the output carries one part's level") transfers across media, even for weakly
       corresponding relations;
    2. **combination rules** transfer only when the relation is genuinely shared (law ↔ visual REG), and otherwise
       harm.
  - A gate is still needed for (2). The pairwise agreement gate is right on the law ↔ visual edge.
- **Implication for RENAT's architecture:** share pass-through and structure knowledge freely across media. Gate
  combination rules per media edge and relation, by measured agreement. Never assume them.
