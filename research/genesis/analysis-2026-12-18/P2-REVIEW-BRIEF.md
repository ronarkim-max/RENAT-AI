# P2 설계 검토 브리프 — 새 동역학 항 발명 (근접 실패 → 상수 적합 → 잔차 증류)

> **설계팀 검토용 초안 — 실행 승인 아님.** 작성 2026-12-18 (Claude, 조사 전용).
> 이 문서를 쓰는 동안 학습, 시뮬레이션, 다운로드, Kaggle 작업은 하지 않았다. 아래 수치는 모두 외부 논문 또는 기존 기록에서 가져왔다.
> 관련 문서: [EXTERNAL-ALTERNATIVES §P2](EXTERNAL-ALTERNATIVES.md), [ANALYSIS-E1-INT (b)·stage-0](ANALYSIS-E1-INT.md), failures F-055–F-058.

## 0. 문제 재정의 (코드 확인 결과)
- **법칙 형태.** `s' = s + 0.01·scale·f(s,u)`. 각 항은 `f_i = A·tanh(E_i) − c·s_i` 꼴로 묶여 있고(bounded v2), "새 f-항"은 곧 새 내부식 `E_i`를 뜻한다.
- **어휘가 닫힌 위치.** 문법이 아니라 훈련 풀이다. INT 적중 111개 가운데 109개가 f-항 골격 457종에서 나왔다.
- **동역학이 정하는 속성.** 동역학이 같은 그룹 안에서 값이 일정한 비율은 pace 0.81, memory 0.72, regularity 0.65, drift 0.61이고, gain·step은 약 0.40이다. 따라서 새 f-항이 겨냥할 속성은 pace·memory·regularity·drift다.
- **목표 신호.** `law_task.categories()`는 `invent.describe()`가 내는 **연속 9차원 기술자** `[peak, ent, ac5, ac25, ac100, gain, resp, lin, drift]`에 임계값(0.15/0.5, 0.4/0.75, ±0.3 등)을 적용한다. 즉 범주로 바뀌기 전의 연속값이 존재한다.
  - 다만 E1 목표는 범주 조합만 저장한다(`combo`). INT 목표에는 연속 `desc`가 있다.
  - 실패 행에는 `best`(일치 비율)만 있고, 최선 법칙이나 어느 속성이 틀렸는지는 없다.
- **비매끄러운 기술자.** `peak`(FFT argmax)와 `lin`(max/sum)은 매끄럽지 않다. 미분 기반 최적화를 쓰려면 소프트 대리(softmax 주파수)가 필요하다.

## 1. 외부 방법 조사 (라이선스는 각 저장소 LICENSE를 raw.githubusercontent로 직접 확인, 12-18)
| 방법 (연도) | 코드 · 라이선스 | 연산 | 핵심 측정 결과 | P2 적합도 |
|---|---|---|---|---|
| [SINDy](https://www.pnas.org/doi/10.1073/pnas.1517384113) / [PySINDy](https://github.com/dynamicslab/pysindy) 2.1.0 (2026-01) | **MIT** | CPU, 초 단위 | 후보 사전에서 희소 회귀(STLSQ)로 항을 고른다 | **증류기 1순위.** 사전을 RENAT 연산으로 직접 구성할 수 있다 |
| [SINDy-PI](https://arxiv.org/abs/2004.02322) (2020) | PySINDy 포함, MIT | CPU | 암시·유리식 동역학에서 기존 확장보다 잡음 강건성이 "수 자릿수" 높다 (구체 수치 없음) | 유리식은 우리 문법에 없다(나눗셈 없음). 참고만 |
| [Weak SINDy](https://arxiv.org/abs/2007.02848) / [E-SINDy](https://arxiv.org/abs/2111.10992) (2021) | PySINDy 포함, MIT | CPU | E-SINDy: 이전 보고보다 2배 넘는 잡음에서 복원, 스라소니–토끼 20년 자료로 LV 학습 | **배깅 → 항 포함 확률.** 하나의 목표가 여러 해를 허용하는 우리 상황에서 안정성 척도로 쓴다 |
| [PySR](https://github.com/MilesCranmer/PySR) 2.7.3 (2026-11) / [SymbolicRegression.jl](https://github.com/MilesCranmer/SymbolicRegression.jl) | **Apache-2.0** (둘 다) | CPU 다중 스레드, Julia | LaSR 표의 Feynman 100에서 59. [Brum 2025](https://arxiv.org/abs/2508.20257): 9개 동역학계에서 비교한 5방법 중 최적 | **증류기 2순위.** 단항·이항 연산자와 중첩 제약을 지정할 수 있어 RENAT 연산으로 제한 가능. 설치(Julia)는 다운로드 승인 필요 |
| [UDE](https://arxiv.org/abs/2001.04385) (2020) / [DiffEqFlux.jl](https://github.com/SciML/DiffEqFlux.jl), [DataDrivenDiffEq.jl](https://github.com/SciML/DataDrivenDiffEq.jl), [예제](https://github.com/ChrisRackauckas/universal_differential_equations) | **MIT** (셋 다) | CPU | 신경 잔차를 적합한 뒤 SINDy로 증류. 희소 자료에서 β≈0.924, γ≈0.815 (참값 0.9, 0.8) | **P2의 골격.** 단, 목표를 궤적이 아닌 기술자로 바꿔야 한다(§2) |
| [AI Feynman](https://arxiv.org/abs/1905.11481) (2020) | [SJ001/AI-Feynman](https://github.com/SJ001/AI-Feynman) **MIT** | CPU, 시간 단위 | Feynman 100/100 (기존 소프트웨어 71), 어려운 세트 15%→90% | 낮음. 대칭·분리성 탐지는 정적 함수용이다 |
| [ODEFormer](https://arxiv.org/abs/2310.05573) (ICLR 2024) | [sdascoli/odeformer](https://github.com/sdascoli/odeformer) **MIT**, pip 0.1.7 | 추론 빠름, 사전학습 가중치 필요 | Strogatz·ODEBench에서 기존 방법 상회 | 궤적 → 식. 옵션 (b)에서만 쓸 수 있다. 출력 어휘가 우리 것과 다르다. 가중치 다운로드는 승인 필요 |
| [LLM-SR](https://arxiv.org/abs/2404.18400) (ICLR 2025) | [LLM-SR](https://github.com/deep-symbolic-mathematics/LLM-SR) **MIT** | LLM API + BFGS | 4개 도메인에서 SR 기준선을 상회, 격차는 OOD에서 가장 크다 | LLM은 골격, 상수는 수치 적합. 학습 금지 하에서는 추론 전용만 가능 |
| [LaSR](https://arxiv.org/abs/2409.09359) (NeurIPS 2024) | [LibraryAugmentedSymbolicRegression.jl](https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl) **Apache-2.0** | 방정식당 ~4 h A100 | Feynman: LaSR 72, PySR 59, AI Feynman 38 | 개념 라이브러리를 쓰지만 재사용 감사가 필요하다 |
| [LLM-SRBench](https://arxiv.org/abs/2504.10415) (ICML 2025) | [llm-srbench](https://github.com/deep-symbolic-mathematics/llm-srbench) **LICENSE 파일 없음** → 코드 재사용 불가 | – | 최고 기호 정확도 31.5% | 평가 설계 참고만 |
| [TPSR](https://arxiv.org/abs/2303.06833) (2023) | [TPSR](https://github.com/deep-symbolic-mathematics/TPSR) **MIT** | 사전학습 트랜스포머 + MCTS | 미분 불가 보상(적합·복잡도)으로 디코딩. 수치는 초록에 없음 | **미분 불가 보상**이라는 점이 우리 범주 목표와 맞다. 다만 사전학습 모델이 필요하다 |
| [PTB-Search](https://www.alphaxiv.org/abs/2607.04108.md) (2026-07) | [panli0/ptb-search](https://github.com/panli0/ptb-search) **MIT** (LICENSE 존재, README상 코드 "중재 후 공개" — 아직 비어 있음) | LLM 100호출/문제 | LLM-SRBench 73.2% vs LLM-SR 49.2% | 항 은행 + 집합 수준 희소 선택. 증류 뒤 항 은행을 관리하는 방식으로 참고 |
| [torchdiffeq](https://github.com/rtqichen/torchdiffeq) / [torchsde](https://github.com/google-research/torchsde) / [diffrax](https://github.com/patrick-kidger/diffrax) | **MIT** / **Apache-2.0** / **Apache-2.0** | CPU 가능 | 미분 가능한 적분기 | 옵션 (a)-미분형에만 필요. 우리 Euler 600단계는 torch만으로 충분하다 |

**행동·기술자 목표에서 식으로 가는 역설계 (궤적 불필요)**
| 방법 | 코드 · 라이선스 | 요지 | P2 관련성 |
|---|---|---|---|
| [ASAL](https://arxiv.org/abs/2412.17799) (Sakana 2024–25) / [ASAL++](https://arxiv.org/abs/2509.22447) (2025-09) | [SakanaAI/asal](https://github.com/SakanaAI/asal) **Apache-2.0** / ASAL++ 라이선스 미확인 | CLIP **지각 임베딩**을 목표로 Sep-CMA-ES가 시뮬레이션 **매개변수**를 탐색한다. ASAL++ ΔOE 0.009±0.004 | 지각 기술자 목표 + CMA-ES로 최적화하는 구도가 우리와 같다. 다만 구조(항)는 바꾸지 않는다 |
| [Shape-constrained SR](https://arxiv.org/abs/2103.15624) (Kronberger 2022) / [Operon](https://github.com/heal-research/operon) **MIT** | | 단조성·볼록성 같은 **정성 제약**을 SR 적합도에 넣는다 | 범주 = 구간 제약으로 보면 hinge 손실과 같다 |
| [QDSR](https://arxiv.org/abs/2503.19043) (2025) / [DRSR](https://arxiv.org/abs/2605.15809) (GECCO 2026) | QDSR [repo](https://github.com/jpbruneton/QDSR) LICENSE 확인 불가 / DRSR 코드 없음 | 식에 MAP-Elites를 적용. QDSR Feynman 91.6% (QD 단독 74%, PySR 65.8%). DRSR은 CMA-ES로 계수를 맞춘다 | 우리 `invent.search`가 이미 MAP-Elites다. 셀 기술자를 6속성으로 두면 QD 아카이브가 곧 목표 커버리지가 된다 |
| [pyribs](https://github.com/icaros-usc/pyribs) 0.12.2 | **MIT** | CMA-ME, CMA-MAE | 상수와 잔차 계수를 QD로 적합할 때의 기성 구현 |
| [BOSS](https://arxiv.org/abs/2010.00979) (NeurIPS 2020) | [henrymoss/BOSS](https://github.com/henrymoss/BOSS) **Apache-2.0** | 문법 기반 문자열 커널 GP로 BO | 시뮬레이션이 비쌀 때 구조 BO. 우리 시뮬레이션은 싸서 우선순위가 낮다 |
| [DoLQ](https://proceedings.mlr.press/v306/song26x.html) (ICML 2026) | [Bon99yun/DoLQ](https://github.com/Bon99yun/DoLQ) LICENSE 확인 불가 | LLM이 정성·정량 평가를 함께 하며 ODE 탐색을 안내 | 정성 평가를 목적함수로 쓴다. 참고만 |
| [APPS](https://arxiv.org/abs/2409.01416) (2024) | [APPS-ODE](https://github.com/jiangnanhugo/APPS-ODE) **MIT** | 위상 초상 스케치로 능동 질의. Strogatz NMSE 0.29 vs ODEFormer 0.93 | 후보 사이의 행동 불일치로 다음 실행을 고른다. 1단계 시뮬레이션 배분에 쓸 수 있는 아이디어 |
| [LLM-ODE 집계자료](https://arxiv.org/abs/2607.00733) (2026-07) | 코드 없음 | **요약 통계만으로** ODE 구조와 매개변수를 추정 | 궤적 없이 통계 목표로 구조를 찾는 가장 가까운 선례 |

**외부 근거 요약**
- 기술자나 범주 목표에서 **새 항을 증류한** 검증 사례는 찾지 못했다.
- 가장 가까운 것은 세 가지다:
  - 지각 목표 + 매개변수 탐색 (ASAL);
  - 정성 제약 SR (Kronberger);
  - 궤적 목표 잔차 증류 (UDE/SINDy).
- P2는 이 셋을 조합하는 **새 시험**이다. 외부 성공률을 그대로 옮겨 기대할 수 없다.

## 2. "범주 목표의 잔차"란 무엇인가 — 설계 답
| 옵션 | 정의 | 맞는 도구 | 판단 |
|---|---|---|---|
| (c) **구간 hinge** (권고) | 원하는 범주의 임계 구간에서 연속 기술자가 벗어난 거리의 합, `L = Σ_k dist(d_k, I_k(want))`. memory처럼 ac25·ac100 두 값으로 정해지는 속성은 해당 성분을 모두 쓴다. L=0 ⇔ 6/6 | CMA-ES 또는 pyribs (미분 불필요) | 코드 변경이 가장 작다. 임계값이 고정이라 평가 기준을 바꾸지 않는다 |
| (a) 소프트 대리 | peak argmax를 softmax 주파수로, 임계를 시그모이드로 바꿔 미분 가능하게 만든다 | torch 자동미분 (torchdiffeq 불필요) | (c)가 지역 최소에 막힐 때만 쓴다. 대리와 실제 범주가 어긋날 위험이 있다 |
| (b) 궤적 템플릿 | 원하는 속성을 가진 기존 법칙의 궤적을 목표로 삼는다 | UDE/SINDy, ODEFormer | 템플릿 선택이 임의적이고, 기존 풀로 끌려가 새로움을 해친다. **비권고** |
- **"잔차"의 정의.** 상수 적합 뒤 남은 hinge L>0이다. 잔차 항은 `E_i ← E_i + g_θ(x0,x1,u)`로 둔다. g_θ는 매끄러운 기저 16–32개(RBF 또는 저차 다항)의 계수이며, 목표별로 CMA-ES로 맞춘다.
- **증류.** 적합한 법칙의 4개 구동 궤적이 방문한 상태에서 `(x0,x1,u) → g_θ` 표본을 얻는다. 이 단계는 일반 회귀라 시뮬레이션이 들지 않는다.
  - 여기에 RENAT 연산만으로 만든 사전을 두고 STLSQ(PySINDy) 또는 PySR(연산자 제한)로 증류한다.
  - 이것이 UDE 레시피에서 "목표만 바꾼" 형태다.
- **식별 불가.** 6개 범주 목표는 해를 많이 허용한다. 따라서:
  - 시드 여러 개 × E-SINDy 배깅으로 **항 포함 확률**을 보고하고,
  - 증류한 식은 반드시 **실제 시뮬레이션으로 6/6을 다시 확인**한다.

## 3. 문법과 Rust 실행기 제약 (rust/renat-core 소스 확인)
- **`invent.rs` 연산 목록.** `parse()`는 JSON 연산 문자열을 다음 고정 목록과 대조한다.
  - op1: `sin, tanh, neg, sq, abs, frac, sign, gauss, step`.
  - op2: `add, sub, mul, max, min`.
  - 목록에 없으면 `unknown op`을 낸다. `law_task.check_grammar`와 `lawcheck.rs`가 허용하는 것은 v2(5개 op1), v3(+frac, sign)뿐이다.
- **결론.**
  1. **기존 연산의 새 조합은 변경 없이 실행된다.** 증류기를 이 연산으로 제한하면 발명 항이 곧바로 law-sim과 law-check를 통과한다.
  2. `gauss`와 `step`은 실행기(Rust·Python 모두)에 **이미 구현되어 있다.** 문법 v4로 허용만 하면 되고, 실행기는 바꾸지 않는다(단 문법 버전 변경 = 새 과제 버전).
  3. 나눗셈·exp·log·거듭제곱 같은 **진짜 새 연산**은 다음을 모두 바꿔야 한다: `invent.rs::ev`, `invent.py`의 `_OP1_FN`/`to_py`, `lawcheck.rs`, `law_task.check_grammar`, `tests/test_rust_parity.py`. 이는 코드·프로토콜 변경이라 P2 1차 범위에서 제외한다.
- **457항 밖에서 문법으로 표현 가능한 후보 (가설, 측정 전).**
  - 3차 결합 `mul(x0, sq(x1))` (반데르폴·더핑 꼴);
  - u 곱 결합 `mul(u, x1)` (매개변수 구동);
  - `sin(add(x0, mul(c,u)))` (위상 구동);
  - `frac(mul(c, x0))` (톱니·위상 감기);
  - `max/min` 조각 선형 (이완 진동);
  - `sign(x0)·abs(x1)` (마찰형).
  - 실제로 457항 밖인지는 `scripts/laws/int_novelty.py`의 골격 비교와 아래 기능 동등 검사로 판정한다.

## 4. 위험과 "진짜 새롭고 유용한 항"의 증거
- **dev 과적합.** dev_new는 INT·E1에서 여러 번 쓰였고, E1 final도 이미 열렸다.
  - 증류 항의 유용성은 **새 봉인 세트**에서만 확증한다. 세트 생성 절차와 크기는 설계팀이 결정한다.
- **"Library Learning Doesn't" 위험.** [arXiv 2410.20274](https://arxiv.org/abs/2410.20274)는 라이브러리가 사실상 1회용이 되는 현상을 보고했다. 이를 막기 위한 필수 증거:
  1. **재사용.** 발명 항을 A 라이브러리에 추가했을 때, 그 항이 들어간 적중이 **서로 다른 목표 ≥ 2개**에 있고, 새 적중의 ≥ 20%가 발명 항을 쓴다.
  2. **무작위 대조.** 같은 수, 같은 복잡도(노드 수 ±1)의 무작위 문법 항에 계수를 똑같이 적합해 추가한 라이브러리보다 봉인 세트 적중이 높다.
  3. **기능적 새로움.** 방문 상태 표본에서 457항 각각에 아핀 적합을 했을 때 상관 < 0.95여야 한다. 골격만 다른 동치는 새로움으로 세지 않는다.
  4. **실행 재확인.** 증류한 기호식으로 6/6을 다시 얻는다. g_θ(비기호)로만 맞춘 적중은 세지 않는다.
- **stage-0 관문의 약점.** 기존 0단계는 변별력이 없었다(무작위 100개 중 5/6 도달 ≈ 0.50). 그래서 아래 1단계는 처음부터 **무작위 항 대조 팔**을 포함한다.

## 5. P2 검토 초안 (1쪽)
- **가설.** 근접 실패 목표 일부는 상수만 다시 맞추거나 기존 항을 조합하는 것으로는 닿지 않고, 457항 밖의 f-항이 필요하다. 구간 hinge 잔차를 목표로 적합하고 RENAT 연산으로 증류한 항은 다른 목표에서도 재사용된다.
- **선행 조건 (비용 0, 실행 아님).** 사전등록 문서에 다음을 고정한다:
  - 기록 형식: 실패 행에 최선 법칙, 속성별 일치 6비트, 연속 desc 추가;
  - hinge 정의;
  - 사전(dictionary) 목록;
  - 무작위 대조 생성 규칙.
- **1단계 — 첫 결정적 저비용 시험 (CPU만, 학습 0).**
  - 대상: dev_new에서 A∪INT가 맞히지 못한 48개 목표 중 hinge가 가장 작은 시작 법칙이 있는 것. 시작 법칙은 기존 accepted 풀의 저장된 desc에서 조회만 하므로 시뮬레이션이 들지 않는다.
  - 팔 (목표당 시뮬레이션 300으로 같게, 시드 3):
    - **K** 상수만 CMA-ES;
    - **R** 상수 + g_θ;
    - **Rrand** 상수 + 같은 자유도의 무작위 문법 항 계수;
    - **A+** 기존 A 탐색에 같은 추가 예산.
  - **Go:** R의 6/6 도달 목표가 max(K, Rrand, A+)보다 ≥ 5개(48개 중) 많다. 동시에 R 도달의 ≥ 50%에서 증류식이 실행 재확인으로 6/6을 유지한다.
  - **No-go:** R ≤ K+2 또는 R ≈ Rrand. 이 경우 "병목은 항이 아니라 상수·조성"으로 기록하고 P2를 닫는다. 실패를 성공으로 재해석하지 않는다.
- **2단계 — 증류·감사 (1단계 Go일 때만).** PySINDy STLSQ로 증류한다(PySR은 Julia 설치 승인 후). 이어서:
  - int_novelty와 기능 동등 검사;
  - 발명 항 K개를 A 라이브러리에 추가한 팔 vs 같은 수의 무작위 항 팔을 dev_new에서 비교하고, 재사용을 감사한다.
- **3단계 — 확증.** 새 봉인 세트에서 A+발명 항 vs A+무작위 항을 한 번만 연다.
  - **성공:** ≥ +3 pp이고 재사용 기준 충족.
  - **실패:** 차이 없음 → 기록하고 중단.
- **연산량 (추정).** E1 A는 시뮬레이션당 약 0.06 s(6.22 s/100회)다. 1단계는 48 × 4팔 × 300 × 3시드 ≈ 17만 회 ≈ 3 CPU-h. 2단계 증류는 분 단위. T4·Kaggle은 0.
- **자료·권리.** 모든 법칙과 궤적은 내부 문법에서 생성한다.
  - 외부 자료와 모델 가중치는 쓰지 않는다.
  - 코드 흡수 후보는 MIT·Apache-2.0만 둔다: PySINDy, PySR, pyribs, torchdiffeq.
  - LICENSE가 없는 저장소(llm-srbench, QDSR, DoLQ, ASAL++, LLM-ACES)와 PTB-Search 미공개 코드는 아이디어 참고만 한다.
  - 패키지 설치는 별도 다운로드 승인이 필요하다.
- **Codex 의존·중복 회피 (12-18 fetch: `codex/*` 마지막 커밋은 12-17 20:41 `2ffb3fe`, 이후 없음).**
  - P2는 순방향 대리 F, 잠재 반응 예측기, 신경 연산자를 **만들지 않는다**. 실제 Rust 시뮬레이터만 쓰고, g_θ는 목표별 블랙박스 적합이지 시스템을 가로지르는 학습 모델이 아니다.
  - Codex의 다점 관측 함수(`codex/causal-transfer-1217`, 미병합)는 hinge의 보조 목표 후보다. 쓰려면 병합을 Codex와 합의해야 한다.
  - Codex 잠재 연산자가 사전기록 기준을 통과하더라도 P2 1단계에는 넣지 않는다(교란 방지).
- **설계팀 결정 필요:**
  1. 1단계 실행 승인 여부;
  2. 새 봉인 세트의 생성 규칙과 크기;
  3. 문법 v4(gauss·step 허용)를 2단계 사전에 넣을지;
  4. PySR(Julia) 설치 승인.
