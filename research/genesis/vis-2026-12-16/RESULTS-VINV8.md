# VIS-INV-8 results (12-17 02:12 KST): the third-medium gate fails, and the failure is informative

Prereg: `PREREG-VINV8.md` (02:03). Script: `scripts/vis/vinv8.py`. Data: `vinv8.json`.

| relation | law → textures agreement (gate) by op a / b / add / sub / mul / max | law → visual transfer (VIS-INV-4) |
|---|---|---|
| REG | −0.005 / −0.020 / −0.036 / +0.014 / +0.011 / −0.064 | all positive (+0.02 to +0.34) |
| RATE | **+0.162 / +0.146** / −0.003 / +0.031 / −0.010 / +0.003 | all negative |

- **Sign rule:** right in 4 of 12. **ρ = −0.22. Not met.**
- **The pattern is the reverse of the visual one.**
  - The law medium's **RATE** (temporal peak frequency) *does* agree with the texture medium's RATE (temporal spectral
    centroid) for the pass-through operators. Both are frequencies of a 1-D time signal, a genuine correspondence.
  - The law medium's REG (entropy) does not match the textures' autocorrelation-based regularity.
  - Against the visual medium it was the opposite.
- **Conclusion:** correspondences are **pairwise between media**, not properties of a relation that hold everywhere.
  Agreement with a third medium does not license transfer into a second.
  - The right structure is a *graph* of media with a gate on each edge. VIS-INV-6/7 measure exactly that edge signal,
    and it was right on the law ↔ visual edge (6/6).
  - The VIS-INV-8 hypothesis (medium-general rules) is rejected.
- **Useful by-product:** the law ↔ texture edge has a real RATE correspondence for pass-through operators (gate
  +0.15/+0.16), a candidate for a future law → texture transfer test.
