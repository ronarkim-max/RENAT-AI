# VIS-INV-6 results (12-17 01:42 KST): the zero-shot agreement gate. Criterion (2) met, (1) not met

Prereg: `PREREG-VINV6.md` (01:02). Script: `scripts/vis/vinv6.py`. Data: `vinv6.json`.

| pair | zero-shot acc − majority (gate) | transfer (real − vis-only, mean of 12 cells) |
|---|---|---|
| P1 law regularity ↔ vis regularity | **+0.187** | **+0.153** |
| P2 pace ↔ scale | −0.186 | −0.383 |
| P3 memory ↔ vis regularity (reversed) | −0.087 | −0.252 |
| P4 gain ↔ density | −0.298 | −0.285 |
| P5 drift ↔ edges | −0.191 | −0.361 |
| P6 law regularity ↔ density | −0.283 | −0.256 |

- **(2) Sign rule** ("use the law medium only if gate > 0.05"): **right for 6 of 6. Met.** It accepts the one real
  correspondence and rejects all five nominal ones.
- **(1) Spearman ρ = 0.49 (threshold 0.6). Not met.** Among the five negative pairs, the gate's ranking does not
  order *how* harmful they are.
- **Overall: primary not met** (both parts were required).
- **What is established:**
  - The useful part of the gate (deciding whether to use another medium's knowledge at all) works on this set of six,
    with a wide margin: +0.19 for the real pair against ≤ −0.09 for the rest.
  - The signal needs no visual training and never touches the withheld test.
  - Combined with VIS-INV-4, RENAT can **transfer relational operator knowledge across media when the correspondence
    is real, and detect beforehand when it is not.**
- **Limits:**
  - Only one of six candidates was real. A sign rule on 1 positive vs 5 negatives is a small test of its
    *acceptance* side. More real correspondences are needed: new media, or relations defined with the same measurement
    in both media.
  - The correspondences were proposed by the agent. Discovering them, for example by searching law-descriptor ×
    visual-descriptor pairs for high zero-shot agreement, is the natural next step. This gate makes that search
    possible.
