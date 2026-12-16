# FUSION-1 final: rejected — no latent information transfer (12-16 08:40)
Soft tokens: frozen WM-2 GNN per-node states → projector → Gemma-4-E4B (LoRA r8). Four arms with identical rows, steps and code (`row_ids_sha` matched).

| Arm | holdout 8000–8029 /180 (primary) | original 6000–6029 /180 |
|---|---|---|
| R real latent | 10 | 13 |
| S another work's latent | 8 | 16 |
| Z zero latent | 8 | 15 |
| N text only | 7 | 13 |
| R adapter, latent deranged at test | 8 | — |
| R adapter, latent zeroed at test | 6 | — |

Holdout McNemar, R vs others:
- S: 3:1, p=0.63;
- Z: 7:5, p=0.77;
- N: 5:2, p=0.45;
- R with deranged latent: 4:2, p=0.69;
- R with zeroed latent: 5:1, p=0.22.

Original set: R is no better than any other arm (vs S p=0.55, vs Z p=0.75, vs N p=1.0).

## Verdict
**Rejected.** R > S and R > Z are not significant; on the original set R ≤ S, Z.

## What the latent carries vs whether it is used
1. **Sender information (probe, training works 7000–7299 only; no test or holdout item read).**
   - Task: given (work, intent), rank the work's nodes to find the node the reference edit touched. Logistic regression, split by work, 148 held-out cases; chance top-1 = 0.108.
   - Node type + intent → **0.399**.
   - Latent + intent → **0.405**.
   - Type + latent + intent → **0.446**.
   - So the latent does carry answer-relevant information, far above chance. But it is mostly **the same information as the node type**, which the receiver already reads in the text digest. The extra over type is small (+4.7 points, n=148, not tested further).
2. **Receiver usage.**
   - Within one model (the R adapter), deranging or zeroing the latent at test time drops 10 → 8 → 6.
   - This direction suggests the receiver leans on the latent slightly, but neither drop is significant (p=0.69 / 0.22).
   - Across separately trained arms, outputs differ on more than 90 % of items, mostly training noise.
- **Conclusion:** the bottleneck is mainly the **sender** — a frozen world model whose states duplicate the text — not the injection. A better projector or more soft tokens would not fix it.

## Closed, and what replaces it (no further variants of this design)
- Absorbed patterns that send the receiver *task-computing* information:
  - **TransNAR** (Bounsi et al. 2024): LM tokens cross-attend to a GNN pre-trained to *execute* the needed computation (two-phase training).
  - **LatentMAS** (Zou et al., ICML 2026): agents exchange last-layer hidden states / KV caches instead of text; training-free.
- Next design (not run here): the sender must be a model whose states are **trained for the receiver's question**. Candidate senders:
  - the REC JOINT8 port GNN (112/373 on port tasks);
  - the SYN joint program–sound space.
  The receiver should also be RENAT's own small models, not only an LLM.
- The FUSION adapters, evals and items are preserved under `data/`.

## Addendum 12-16 11:30: nonlinear probe (user: do not conclude "no information" from a linear probe)
Gradient-boosted trees, same split (148 held-out cases, chance 0.108):

| Probe | type + intent | latent + intent | type + latent + intent |
|---|---|---|---|
| linear | 0.399 | 0.405 | 0.446 |
| boosted trees | 0.399 | **0.466** | **0.473** |

- Nonlinearly, the latent carries about **7 points** of answer-relevant information beyond node type (≈10 of 148 cases). That is real but small.
- Causal perturbation at test time (deranged / zeroed latent in the R adapter: 10 → 8 → 6, n.s.) shows the receiver uses at most a fraction of it.
- So both sides limit FUSION-1: the sender holds little beyond the text, and the receiver does not extract what little there is.
- Consistent with closing this design. The alternative is a sender trained for the question (TransNAR two-phase or joint training).
