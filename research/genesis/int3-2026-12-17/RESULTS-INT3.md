# RESULTS: INT-3, test-time hindsight adaptation on the target worlds (Kaggle T4, 12-18 07:10–08:15 KST)

**Verdict: NOT MET.** Primary TP ≥ P + 3 pp: TP − P = +0.2 pp, p = 1. Prereg: PREREG-INT3.md (FINAL 12-18 06:55, before any INT-3 number).

## 평가 대상 노출 방식 / Evaluation-target exposure (as required by the user and the prereg)
- **한국어:** INT-3는 시험 시점 적응이다. 모델은 dev_new 목표 조합을 직접 본다.
  - 같은 world(탐색시드) 안에서 1라운드에 105개 목표 전체에 대해 쓴 약 5,000개 법칙을 실행하고, 실제 측정된 속성으로 다시 라벨을 붙인 풀을 만든다.
  - 2라운드의 P(조회)와 TP(그 풀로 LoRA 미세조정)는 이 풀만 쓴다. 다른 출처의 정답은 들어가지 않는다.
  - 다만 한 목표의 탐색이 **같은 world의 다른 104개 목표를 위해 실행한 법칙들**을 재사용하므로, 탐색 1회당 실제로 쓰인 시뮬레이션은 예산 100보다 훨씬 많다.
  - **따라서 P/TP의 0.35는 E1 arm A(0.229), INT-1, INT-2와 같은 조건의 비교가 아니다. 같은 조건 비교는 S, P, TP 사이에서만 성립한다.**
- **English:** INT-3 is test-time adaptation on the dev_new targets themselves.
  - Each world's round 1 executes about 5,000 laws written for all 105 targets, and relabels them with their measured attributes.
  - P and TP draw on that pool. A single target's search therefore reuses executions made for the other 104 targets of the same world, so the effective simulation count per search far exceeds the budget of 100.
  - P/TP's 0.35 is **not** a same-condition comparison with E1 A, INT-1 or INT-2. Only S vs P vs TP are same-condition.

## Result
**Run:** mode full, gpu Tesla T4, t4_cards_visible 2, t4_cards_used 1, precision FP16 autocast forward/backward + GradScaler, LoRA weights FP32, base FP16; eval FP16, used_hours 1.066, parity 1.0, adapter_source dataset_extracted, gen_path unsloth_for_inference; adapter sha256 0348446857150503e46dd23b9e5d7df370596859f134c45d3efe252dd4a6b20b.
- Round 1 (shared): 25734 samples, hits 21, valid 0.6364, pools {'10': 2478, '11': 2529, '12': 2523, '13': 2418, '14': 2470}, sha256 1b93079d227f….
- TTT world 10: own 1981 + replay 1981, 248 steps, 4158 tok/s, loss [0.2103]→[0.1986], NaN 0.
- TTT world 11: own 1993 + replay 1993, 250 steps, 5375 tok/s, loss [0.2055]→[0.1655], NaN 0.
- TTT world 12: own 1955 + replay 1955, 245 steps, 5346 tok/s, loss [0.1655]→[0.2181], NaN 0.
- TTT world 13: own 1903 + replay 1903, 238 steps, 5379 tok/s, loss [0.1879]→[0.1943], NaN 0.
- TTT world 14: own 1940 + replay 1940, 243 steps, 5379 tok/s, loss [0.1784]→[0.1657], NaN 0.

| arm | searches | hit rate | combos ever hit | hits r1 / lookup / model | novel hits | r2 valid | r2 mean match | r2 pool-copy | r2 hits with H1 pool law |
|---|---|---|---|---|---|---|---|---|---|
| S | 525 | **0.0610** | 22 | 21 / 0 / 11 | 11 | 0.6302 | 2.566 | 0.031 | 1.0 |
| P | 525 | **0.3524** | 60 | 21 / 163 / 1 | 1 | 0.6257 | 2.535 | 0.0325 | 0.9939 |
| TP | 525 | **0.3543** | 60 | 21 / 163 / 2 | 2 | 0.5516 | 2.553 | 0.0398 | 0.9939 |

- **Primary:** TP − P = +0.2 pp vs margin 3 pp, n=105, p = 1. NOT MET.
- Secondary P_vs_S: +29.1 pp, margin 3 pp, n=105, p = 1e-05.
- Secondary TP_vs_S: +29.3 pp, margin 0 pp, n=105, p = 1e-05.

## Reading
- **Test-time training (TTT) adds nothing over plain lookup:** TP − P = +0.2 pp. 163 of TP's 186 hits come from lookup and 21 from round 1; only 2 are new model samples. Relabelling the pool and fine-tuning on it did not teach the model to write new hits.
- **The big jump, S 0.061 → P 0.352, is memory, not learning.** A law written while searching one target often lands on another target. Sharing the pool across targets turns that into hits. That is a search-portfolio effect bought with roughly 50× more simulations per target, not an intelligence gain.
- This matches F-055/F-056: the LLM produces a broad spray of laws (about 64% valid), but its conditional mapping (target → law) is weak.

Raw data: var/int3/full (not committed); PC `results\kaggle\renat-int3-full`. Used 1.066 T4-h.
