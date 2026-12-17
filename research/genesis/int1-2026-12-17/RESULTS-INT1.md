# RESULTS: INT-1, an LLM that writes whole laws from RENAT's search experience (Kaggle T4, 12-17 21:00–23:46 KST)

**Verdict: NOT MET (primary 1 and primary 2 both failed).** Kernel `ronarkim/renat-int1-full` v1; scored with
`scripts/laws/int1_score.py` (paired sign-flip test, 100k permutations).

**Run:** 2.764 T4-h on 1 of 2 visible T4s; FP16 autocast with LoRA in FP32; parity 1.0.
- train0: 3,150 steps, 2,374 tok/s, loss 2.45 → 0.19, no NaN.
- Self-improvement round: 6,700 samples on training prompts, 4,332 valid, 3,121 new laws relabelled onto 106 training combinations.
- **Sampler:** generate set temperature 1.0 and top_p 1.0, so top_k 20 and repetition_penalty 1.1 came from the model's generation_config.json. The INT-2 smoke confirmed this from the same file (sha256 e558847a…).

| arm (dev_new 105 × 5 searches × 100 executions) | hit rate | combinations hit | parse | valid | hits with a law not in training |
|---|---|---|---|---|---|
| R nearest-combination retrieval | 0.000 | 0 | 0.875 | 0.875 | 0 |
| **L0** LoRA LLM | **0.059** | 18 | 0.951 | 0.636 | 31 / 31 |
| L1 after one self-improvement round | 0.053 | 16 | 0.948 | 0.594 | 28 / 28 |
| E1 A (reference, same protocol) | 0.229 | 44 | | | |
| E1 A0 / B / C (reference) | 0.152 / 0.091 / 0.074 | 33 / 25 / 25 | | | |

**Criteria**
- Primary 1: L0 0.059 vs the 0.279 bar fails. L0 − R = +5.9 pp vs margin 5 pp, p = 0.30. NOT MET.
- Primary 2: L1 − L0 = −0.6 pp vs +3 pp, p = 0.995. NOT MET. The self-improvement round did not help.

**What the run does show (measured, not primary):**
- Every LLM hit is a law that does not appear in the training data: 59 of 59 hits across L0 and L1.
- Retrieving training laws never hits an unseen combination (R 0/525). So the LLM writes new expression rules that generalise a little.
- It reached 2 combinations that no E1 arm (A0/A/B/C) ever reached:
  - fast/somewhat/medium/down/up/down
  - slow/irregular/short/up/up/down
- It reached a third, moderate/irregular/short/up/up/none, that E1 A missed.
- Overall it is still about 4× below E1 A, which composes library parts and reranks them with its own forward model.

**Reading (interpretation):**
- Writing whole laws from 25k hindsight pairs teaches the syntax: parse rate 0.95, valid 0.64.
- It does not teach the mapping from the 6 attributes to dynamics well enough to beat search over a curated part library.
- One SOAR-style round on training prompts adds nothing. Relabelled data stays inside the 134 training combinations, so it adds no new attribute pairings.

**Next (decided from this result):**
- INT-3: test-time hindsight on the target worlds. This is the strongest external evidence (SOAR test-time training, Akyürek et al. TTT). Its go/no-go needs L0 valid ≥ 0.30; measured 0.636, so it goes ahead.
- INT-2: the refinement operator.
- Both use the Unsloth offline path.
- Hybrid (LLM proposals reranked by E1's forward model) is a candidate after those.

Raw data: `var/int1/full/{int1.json,rows.jsonl}` (not committed); PC `results\kaggle\renat-int1-full`.

**Caveat added 12-18 07:25 (zero-cost novelty analysis, `scripts/laws/int_novelty.py`, RESULTS-INT2 section):**
- "New law" here means the exact string is not in training. That is not the same as a new structure.
- Across INT-1 and INT-2 hits, the median token edit distance to the nearest training law is 4 (structure only: 2). That is the same as the distance between training laws themselves.
- In 109 of the 111 unique hit laws, the dynamics terms f0 and f1 both come straight from training. The novelty is mostly in the output expression: 60 of 111 output expressions are not in training.
- So the LLM recombines known dynamics and edits the readout. It does not invent new dynamics.
