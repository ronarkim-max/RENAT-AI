# T3v3 결과: 확장 문법(frac·sign)에서의 법칙 발명 내재화 (2026-12-12)

처음 보는 행동 조합 60개, greedy 1회. 판정은 사전등록 기준을 따른다.

| | 문법 적합 | 오라클 통과 | 통과 시 범주 일치 | 범주 일치(전체) | 단계 |
|---|---|---|---|---|---|
| 기반 (v3 프롬프트) | 0/60 | 0 | — | 0 | 문법 위반 58, 해석 불가 2 |
| T3 (v2 어댑터, v3 프롬프트) | 60/60 | 0 | — | 0 | not_steerable 52, dead 8 |
| **T3v3** | 60/60 | **36/60 = 0.60** (Wilson 95% 0.47–0.71) | 0.35 | 0.21 | 통과 36, passthrough 15, dead 9 |
| 탐색 최선-1 (v3 생성기) | — | 0.03 | 0.33 | 0.01 | |
| 탐색 최선-10 | — | 0.47 | 0.55 | 0.26 | |
| 탐색 최선-100 | — | 1.00 | 0.66 | 0.66 | |

- **판정: 사전등록 기준 충족.**
  - 통과율이 기반 0, T3(v2 어댑터) 0보다 높다(0.60).
  - 망각 탐침 v2: 기반 95.0% → 94.2%(−0.8%p, 기준 5%p 이하). 일반 지식 탐침은 97.5%.
- **넓힌 공간에 실제로 닿는다:** 통과 법칙 36개 중 34개가 frac 또는 sign을 쓴다. 즉 v2 문법으로는 쓸 수 없는 법칙이다.
  - 학습 법칙의 복사는 0개, 같은 골격도 0개다.
  - 학습 법칙과의 행동 거리는 0.30, 내장 법칙과의 거리는 1.45다.
  - 통과한 법칙의 품질 지표는 0.99다.
- **한계 (사실 그대로):**
  - 통과는 늘었지만 **목표 행동에 맞추는 능력은 약하다.** 통과 시 범주 일치는 0.35로, T3(v2)의 0.83이나 탐색 최선-10의 0.55보다 낮다.
  - 전체 범주 일치 0.21은 탐색 최선-10(0.26)에 못 미치고 최선-1(0.01)보다는 훨씬 높다.
  - 해석: 이 어댑터는 넓은 공간에서 **"유효하고 살아 있는 법칙을 쓰는 법"**은 내재화했지만, 목표 조건부 조정은 덜 배웠다.
- **다음:** 목표 조건부 정렬을 보강한다.
  - 이미 있는 환경 수정 경로(`repair`)를 v3에 적용해 첫 시도 다음 단계를 잰다.
  - 또는 목표 일치를 상으로 쓰는 RLVR/필터 SFT를 시도한다. 평가 사례는 쓰지 않는다.
  - T3v3 제안을 씨앗으로 쓰는 탐색이 v3 생성기보다 빠른지도 본다(T3에서는 기준선 대비 유의).
- 파일: `eval/law-eval-*.json`, `eval/score-split.json`, `eval/search-v3.json`, `eval/probe2-t3v3.json`, `eval/train_log.json`(50단계, 약 2.6시간).

## 후속 1: 거절 샘플링 미세조정(RFT) 자료 시도 (12-12 03:40)
- **방법:** T3v3이 훈련 분할의 학습에 안 쓴 프롬프트 400개에 대해 T=0.8로 제안했다(`proposals-t3v3.jsonl`). 이를 정확한 오라클로 검사했다.
- **결과:**
  - 문법 적합 302개.
  - 단계별: 통과 63(16%), dead 156, passthrough 46, not_steerable 37.
  - 통과한 63개의 범주 일치 수(6개 중) 분포: 0:13, 1:12, 2:13, 3:15, 4:7, 5:2, **6:1**.
- **해석:**
  - 샘플링 온도 0.8에서는 통과율이 greedy의 0.60에서 0.16으로 떨어진다.
  - 범주 일치는 거의 우연 수준이다. 따라서 자기 제안 거절 샘플링으로는 목표 조건부 자료가 사실상 나오지 않는다(정확 일치 1개). **이 경로는 기각한다.**
  - 학습 자료(탐색으로 찾은 법칙)는 구성상 목표와 정확히 일치한다. 그러므로 약점의 원인은 자료의 질이 아니라 **학습량**(400행, 50단계)일 가능성이 크다.
- **다음 등록 (T3v3b):**
  - T3v3에서 이어서, 학습에 안 쓴 훈련 분할 1,520행 중 800행(seed 1, sha는 파일 참조)을 1 epoch 더 학습한다. 약 5시간 걸린다.
  - 같은 평가 60개로 잰다.
  - 판정: 통과 시 범주 일치와 전체 범주 일치가 T3v3보다 높고(짝 비교), 통과율이 0.05 넘게 떨어지지 않고, 망각 v2 하락이 5%p 이하이면 "학습량이 목표 조건부 정렬을 높인다"고 판정한다.

## 후속 2: 같은 하네스(환경 관찰로 2회 수정)에서의 T3v3 (`eval/law-eval-t3v3-repair2.json`)
- 첫 시도 0.60, 수정 후 0.60, 회복 0. 범주 일치도 그대로다(통과 시 0.35, 전체 0.21).
- 비교: T3(v2)는 같은 하네스에서 첫 시도 8 → 최종 14/60이었고, 6건을 회복했다.
- 해석:
  - T3v3은 오라클 관찰(단계와 행동 불일치)을 받아도 답을 고치지 못한다.
  - 목표 정렬과 수정 모두 학습량 부족 가설과 맞는다. T3v3b(+800행)에서 다시 잰다.

## 후속 3: 모델 → 발견: T3v3 제안을 씨앗으로 쓴 v3 탐색 (사전등록: `scripts/t3v3_seeded_search.py`)
- 씨앗은 T3v3 제안 400개 중 문법에 맞는 302개다. 학습에 안 쓴 훈련 분할 프롬프트에서 나왔다.
- 짝 20개(seed 1400–1419), 예산 15,000(제안 평가 포함).
- **이륙 평가 수 중앙값: 1,400 → 600**(단측 p = 0.003). 최종 칸 33.5 대 34.0, 조합 201 대 202로 손실이 없다.
- **판정: 채택.** 표적 조준(범주 일치)은 약하지만, 모델이 v3 공간의 **살아 있는 법칙의 분포**를 배워 탐색을 앞당긴다.
  - 이것이 신경망 → 탐색 순환의 한 바퀴다. T3(v2)에서는 GBNF 기반 모델 씨앗 대비 유의하지 않았다.
- 참고: v3 생성기 자체의 이륙이 이미 빠르다(1,400). 이득의 절대 크기는 작다.

## 정정 (12-12 11:40): 다양성 지표 추가
- 궤적 S2의 붕괴를 본 뒤, 모든 law-eval에서 **서로 다른 통과 법칙 수**를 다시 셌다.
  - T3v3: 통과 36개 중 서로 다른 법칙 **11개**(가장 많이 반복된 것이 11회, 그다음 8회). 60개 답 전체로는 서로 다른 답이 18개다.
  - T3(v2): 통과 8개가 **모두 같은 법칙 하나**였다. 60개 답 전체로는 서로 다른 답이 16개다.
- 따라서 "처음 보는 목표에 대한 통과율"은 목표마다 새 법칙을 만든 능력을 과대평가한다. 정확히는 다음과 같다.
  - T3v3: 60개 목표에 대해 통과하는 v3 전용 법칙 11개를 냈고, 범주 일치는 낮다.
  - T3: 통과 법칙 1개.
- T3v3의 사전등록 판정(통과율)은 그대로 두되, 이 한계를 함께 적는다. 이후 모든 법칙 평가는 "서로 다른 통과 법칙 수"와 "목표별 범주 일치"를 필수로 보고한다.
- T3 결과 문서(`t3-law-2026-12-11/RESULTS.md`)에도 같은 정정을 붙인다.

## T3v3b result (12-13 02:36, same 60 items, same combos in pairs)
| | T3v3 (same-day re-measure 12-12) | **T3v3b (+800 rows, 1 epoch)** |
|---|---|---|
| Oracle pass | 0.60 | **0.85** (McNemar 5 vs 20, p=0.004) |
| Category match given pass | 0.352 | 0.444 |
| Overall category match (pass × match, per case) | 0.211 | **0.378** (paired +0.167 [0.078, 0.256]) |
| Forgetting probe v1 / v2 | 0.975 / 0.942 | 0.975 / 0.950 |
| **Distinct passing laws** | **11** | **6** (most common answer 22/60) |

- **Pre-registered rule met:** pass up, overall category match up, no forgetting. So "more training raises goal-conditioned alignment" is confirmed.
- **But diversity collapsed:** 11 → 6 distinct passing laws. It concentrates on one formula family (`c·tanh(...)`).
  - This repeats the S1/S2 mode collapse. More passes alongside less invention diversity suggests it learned to converge on high-scoring templates.
  - In TC-01 terms this is not progress toward transformational creativity.
- **Decision:**
  - T3v3b is adopted only for its gain in **goal alignment**. As a law-invention model it is a **conditional pick**, judged together with the Stitch + seeded-search system's diversity.
  - Stop here with more same-format self SFT on 4B (minimize repetition).
  - The next lever is not more data volume but learning objectives and sources that preserve diversity: on-policy distillation from an open teacher, diversity rewards/filters, and the existing MAP-Elites/Stitch search.
