# RESULTS: ARR-1, RENAT's own arrangement network on PDMX (PREREG-ARR1.md)

## Model and data
- **Model:** a 476,688-parameter GRU with a tied head (prereg cap 1.5 M; deviation recorded before any test result).
- **Data:** 8,138 PDMX songs (4/4, no license conflict): train 7,088, val 405, test 359, held-out genre (folk) 286.
- **Vocabulary:** 3,360 texture tokens per role-bar (density × polyphony × register × 32 rhythm classes).
- **Training:** 6 epochs on 2 sandbox CPU cores, 14 minutes in total.

| test | unigram | repeat-prev | Markov-2 (best baseline) | **GRU** | gain vs best | criterion |
|---|---|---|---|---|---|---|
| T1 unseen songs (bits/role-bar) | 5.96 | 4.96 | 4.40 | **3.67** | **16.7%** | ≥ 5%: **MET** |
| T2 unseen genre: folk | 5.70 | 4.87 | 4.16 | **3.38** | **18.8%** | ≥ 3%: **MET** |

**T3, originality and structure of 200 sampled 32-bar plans: MET by the prereg rule**

| | GRU | Markov | real test songs |
|---|---|---|---|
| verbatim 8-bar copies of train | **0.0%** | 0.06% | |
| self-similarity, lag 4 | 0.029 | 0.013 | **0.115** |
| self-similarity, lag 8 | 0.020 | 0.002 | **0.071** |

The GRU's repetition structure is closer to real music than Markov's on both lags, which is what the prereg asked.

**Honest reading of T3.**
- The GRU still repeats about 4× less than real arrangements do. It generalises (T1 and T2, including to an unseen
  genre) and does not copy.
- It has not learned the 4- and 8-bar return structure that makes arrangements sound designed. That is the next
  bottleneck, ARR-2.
- Known external mechanisms for explicit return are copy/pointer attention over earlier bars and relative attention
  (Music Transformer, anticipation's long context). These are to be absorbed, not reinvented.

**Not shown.** Musical quality. That needs listening: CREATE-7 will render ARR plans through RENAT against the rule
arrangement and against AMT (CREATE-6).

## Efficiency
The whole model is 0.48 M parameters, about 1.9 MB in fp32. Sampling a 32-bar plan takes milliseconds on a CPU. For
comparison, the external AMT (360 M parameters) generates 30 s of accompaniment in about 14 s or more on the GTX
1660 in fp32 with eager attention.
