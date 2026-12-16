# EMB-G: does a frozen pretrained language representation (Gemma-4, local) fix paraphrase generalisation? (pre-registered 12-16 14:15 KST, before the embeddings exist)

- **Input:** `var/pc/emb/gemma_phrases.npz`. Each of the 87 fixture phrases is embedded once by the existing Gemma-4
  snapshot (revision 4ecc2ba…, 4-bit, no labels). It is a frozen input representation: no fixture label ever reaches
  Gemma, and the coreference network is trained only on the train fixtures as before.
- **Arms** (same trainer, seed 0, 30 epochs, same train file as EMB-A2):
  - **H:** existing hybrid (char-bag words + pointer + rule evidence).
  - **HG:** H plus the Gemma phrase vector (middle-layer mean, L2-normalised), projected and added to each word token.
  - **HGl:** as HG but with the last-layer mean. Reported only, to say which layer carries the meaning.
- **Primary criterion:**
  - testB (unseen paraphrases), full accuracy: HG > H by McNemar p < 0.01, with HG ≥ 0.5 (H was 0.122).
  - Guard: testA full accuracy for HG is not lower than H by more than 0.01.
- **Reported:** per-component accuracy (target, attr) and p95 latency of the network with the phrase vectors cached.
- **Stated limit:** at run time an unseen phrase needs one Gemma forward pass, which is far slower than the 10 ms fast
  path. If HG passes, the next step is distilling the phrase space into a small encoder, tested on a fresh set of
  paraphrases (testC) that the distillation never saw.
