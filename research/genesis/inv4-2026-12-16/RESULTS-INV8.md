# INV-8 results (12-16 23:48 KST): RENAT's own forward model. Criteria not met

Prereg: `PREREG-INV8.md` (21:52). Script: `scripts/laws/inv8.py`. Summary: `data/inv8-summary.json`.

- **Own forward model:** an MLP trained in 2 s, about 470 steps (the pre-registered "2 epochs" schedule, batch 512, on
  119,799 rows), with a validity head trained on 20 k random sims (valid rate 0.45).
- **Diagnostic:** on 167 simulator compositions that realise unseen-8 combinations, per-key accuracy is
  0.76 / 0.70 / 0.62 / 0.50 / 0.42 / 0.32, and all six keys are right in only 1.2%. It does not generalise to unseen
  combinations.

| set | INV4 | INV6 (Table forward) | INV8 (own forward) | INV8 vs INV4 | INV8 vs INV6 |
|---|---|---|---|---|---|
| strict 30 (270 pairs) | 122 | **172** | 154 | 46:14, p = 4e-5 | **12:30, p = 0.008 (worse)** |
| unseen 8 (120 pairs) | 32 | 28 | 36 | 18:14, p = 0.60 | 13:5, p = 0.10 |

- **Criterion 1** (unseen: INV8 > INV4, p < 0.05): **not met** (18:14).
- **Criterion 2** (strict: INV8 not significantly worse than INV6): **not met.** INV6 is better, 30:12, p = 0.008.
- **What is true:** RENAT's own forward model clearly improves its proposer on the strict set (+26%, p = 4e-5). It is
  the network side's best result on the strict set so far, but it stays below Table's verifier.
- **What fails:** neither forward model helps on unseen combinations. INV8 has a weak edge over INV6 there (13:5),
  but it is not significant.
- **Root cause (diagnostic):** a per-key classifier over composition features is right about single keys but almost
  never about the conjunction on unseen combinations.
  - That is a compositional-generalisation failure, the problem the absorption map points to: execution
    decomposition (ExeDec) and test-time learning (INV-9, now running).
  - It is not a capacity problem: training took 2 s on 470 steps, so the fit was also small.
