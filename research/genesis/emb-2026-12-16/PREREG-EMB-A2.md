# EMB-A2 prereg: binding speech, pointing, pinch, scene, sound features and edit history into one edit intent (12-16 08:20)
Joint plan: Table `docs/EMBODIED_CO_CREATION.md` (E0–E2) and AI `EMBODIED_INTERACTION.md` (A2). Replay fixtures only: no microphone, camera or model download. First AI-side component of the co-creation loop.

**Honesty note:** one H training run (12-16 07:55) was evaluated on testA before this prereg. It exposed an encoding bug: the previous edit's attribute was not an input, so "again" / "neighbour" scored ~0.1. The bug is fixed and H and L are retrained. Numbers from that run are not reported as results.

## Fixtures (`scripts/embodied/coref.py make`)
- **Material:** real REC-5 works (3–6 voices with measured level and brightness) laid out as objects on a canvas.
- **Input stream:**
  - Korean transcript tokens with timestamps;
  - a 60 Hz pointer trajectory: wandering, moving to the referent around the deictic word with timing jitter, dwelling, then drifting; with occlusion gaps and idle waving at a non-referent;
  - pinch ratio for "이만큼";
  - the previous edit (history).
- **Reference types:** deictic near / far, "again" (repeat the last edit on a new referent), "neighbour" (correction to the object next to the last one), descriptive (bass, brightest, loudest — needs sound features), amount (pinch).
- **Splits:**
  - train: 6,000 cases, works seed % 5 ≠ 0;
  - **testA:** 600 cases, held-out works, training vocabulary, harsher timing jitter (σ 0.25 s vs 0.12) and more occlusion;
  - **testB:** 600 cases, held-out works, **unseen paraphrases** for every attribute and reference word.

## Arms
- **R:** deterministic late fusion — keyword rules plus the object nearest the pointer at the deictic word's time. This is what a careful engineer writes.
- **L:** learned joint model (2-layer transformer over word, pointer-sample and candidate tokens; ~0.3 M parameters).
- **H:** L plus the rule cascade's per-candidate evidence (pointer distance at each word time, distance to the last target, the rule's vote) as input features — the algorithm inside the representation.

## Verdicts (full = target, attribute, direction and magnitude all right; McNemar)
- **Learned fusion beats engineered late fusion under realistic noise:** H > R on testA, p < 0.05.
- **Algorithm-in-representation helps:** H > L on testA, p < 0.05.
- **Latency:** p95 per decision ≤ 10 ms on one CPU thread. The fast path must never call an LLM per frame.
- **testB** is reported without a verdict. It is expected to fail for every arm: with no pretrained language knowledge, unseen paraphrases cannot be understood. That measures the gap to fill by absorbing a multilingual text/speech encoder (approval needed for any download).
