# TRANSFORM-INTERNALIZE (12-18 오후): 닫힌 어휘를 넘는 연산·표현 발명, 탐색 지식의 신경망 내재화 — 외부 조사와 설계안

**성격:** 조사만 했다. 학습·설치·모델/데이터 다운로드·Kaggle·PC 작업은 없다. 판정(F-055~F-059)과 봉인 세트(S_new 18, S_inv)는 바꾸지 않는다.
- 근거 지시: 12-18 11:40. P2 잔차 증류 중단(F-059, 기록 보존). 닫힌 동역학 어휘 극복 조사. 사람이 추가한 연산과 AI가 발명한 연산을 엄격히 구분. 시스템·신경망 단독·작품·자원을 분리 측정.
- 이미 다룬 것은 반복하지 않는다: [EXTERNAL-ALTERNATIVES](EXTERNAL-ALTERNATIVES.md)(HySynth, PTB-Search, LaSR, LILO 수치, Library Learning Doesn't/TroVE), [P2-REVIEW-BRIEF](P2-REVIEW-BRIEF.md)(SR 계열·SINDy·KAN·SymTorch), [CODEX-COMPLEMENT](CODEX-COMPLEMENT.md), [EVAL-RESTRUCTURE](EVAL-RESTRUCTURE.md)(6분류), [SAME-SIZE-GAINS](SAME-SIZE-GAINS.md), [ART-EVAL](ART-EVAL.md), Rust v5(`research/rust-newops-2026-12-18` RUST-NEWOPS.md).
- **라이선스:** 12-18에 `raw.githubusercontent.com/<repo>/{main,master}/LICENSE*`를 직접 확인했다. "LICENSE 없음"은 그 경로에 파일이 없다는 뜻이며, 그런 코드는 흡수 전에 저자 확인이 필요하다. 이 세션에서는 GitHub API와 github.com 페이지가 차단되어(403) 날짜는 논문·블로그 날짜를 썼다.
- 수치는 원문(초록·본문) 기준이다. 정량치가 초록에 없으면 "정량 미확인"으로 적었다.

## 0. 핵심 발견 (증거 요약)
1. **외부 문헌의 "발명"은 대부분 정의적 추상화다.** DreamCoder·Stitch·babble·ReGAL·ADF·Pang 라이브러리가 그렇다. 기존 연산의 합성에 이름을 붙이는 것이라 **표현력은 그대로**이고, 사전분포와 기술 길이만 바뀐다. RENAT 6분류로는 분류 2이며, 분류 4(표현 체계 확장)가 아니다.
2. **표현력을 실제로 넓히는 외부 경로는 셋뿐이다.**
   - (a) 학습된 매개 함수: KAN 스플라인, [S2KAN](https://www.alphaxiv.org/abs/2512.07875.md)의 밀집 잔차, UDE의 g_θ, Houdini 신경 모듈.
   - (b) LLM이 쓴 임의 코드 원시항: [ReDS](https://neurips.cc/virtual/2026/169890), FunSearch/AlphaEvolve, LLM-SR.
   - (c) 사람이 추가한 연산: RENAT v5의 plog·pdiv.
   - (a)만 출처가 순수하게 "AI 생성"이다. (b)는 사전학습 지식의 **회상**일 수 있다.
3. **(a)의 RENAT 실패(F-059)는 g_θ를 목표마다 따로 맞춘 데서 온다고 본다.** 그래서 비희소(항 25개 중앙값)·비강건(섭동 유지 0/17)·식별 불가(R-desc)가 됐다.
   - 외부에서 학습 원시항이 재사용된 사례는 **여러 과제에 공유된** 원시항이다. 예: Houdini 라이브러리, S2KAN의 MDL 게이트. DreamCoder의 원리인 "여러 문제를 함께 압축"도 같다.
   - → **경로 I1: 목표 간 공유 학습 원시항** (§5b).
4. **재사용은 거의 측정되지 않는다.**
   - [ReGAL](https://arxiv.org/html/2401.16467v2)은 재사용을 그림(상위 5개 helper 호출)으로만 보였고, helper가 오히려 13건의 실패를 만들었다.
   - [Pang](https://ctpang.substack.com/p/arc-agi-2-sota-efficient-evolutionary)은 재사용률을 보고하지 않았고, 계획한 추상화 단계도 구현하지 않았다.
   - [SkillEvolBench](https://arxiv.org/html/2605.24117)(2026-05): 가공하지 않은 궤적 재사용이 증류한 기술보다 낫다(ESR 37.6%). 라이브러리가 커질수록 처음 보는 과제 성능이 떨어졌다(Gemini 3 Flash 35.6→27.8%).
   - → 프로토콜에 **원자료(적중 법칙 자체) 대조군**을 넣는다.
5. **개방형 진화 프레임워크의 이득 상당수는 단순 기준선과 구별되지 않는다.**
   - [Gideoni·Risi·Gal 2026](https://arxiv.org/html/2602.16805v1): 순차 조건 표본(SCS)이 ShinkaEvolve와 9문제 중 6개에서 같거나 낫다. 자동 scaffold는 val→test에서 10% 넘게 떨어진다.
   - [El 2025](https://arxiv.org/html/2510.06711v1): 설계된 에이전트는 49.0→55.9이지만, 대부분 데이터셋에서 설계 비용을 회수하지 못한다.
   - → 무거운 진화 프레임워크를 먼저 들이지 않는다.
6. **내재화는 출력 감독이 아니라 실행 피드백이 포함된 과정 감독에서 성공했다.**
   - SoS: 최적 경로만 학습한 모델 대비 +25%.
   - Searchformer: 1/5–1/10 크기로 Sokoban 93.7%.
   - Dualformer: fast 80% vs solution-only 30%.
   - [SOAR](https://arxiv.org/html/2507.14172v2) 절제: 균일 hindsight 32.38 < 정답만 34.67 < greedy-diverse 36.46. INT-1의 균일 재라벨 실패(F-055)와 같은 방향이다.
   - 다단 계산은 System-1로 증류되지 않는다: [GSM8k CoT 증류 7.13% vs 교사 52.77%](https://arxiv.org/html/2407.06023).
7. **신경망 단독과 시스템의 차이는 프런티어에서도 크다.**
   - AlphaGo Zero 원시 망 3,055 Elo vs MCTS 5,185 Elo ([출처 인용](https://greaterwrong.com/posts/HAMsX36kCbbeju6M7/is-alphazero-any-good-without-the-tree-search/answer/qdWYtZ3LtBqbt32qp)).
   - 탐색 없는 체스 270M은 2,895 Elo에 도달했지만 주석 150억 개가 필요했고, 저자도 "완전한 증류는 아직 불가"라고 적었다 ([Ruoss 2024](https://arxiv.org/abs/2402.04494)).
   - → 신경망 단독 지표를 따로 보고하는 것이 필수다.
   - [ThetaEvolve](https://arxiv.org/pdf/2511.23473)는 진화 루프 안 RL 뒤 **추론 전용 체크포인트가 처음 보는 과제에서도 나아진** 사례다(Hadamard 평균 0.4920→0.5231). 다만 원천 과제 1개, 모델 2개의 근거다.

## 1. 프로그램 합성·라이브러리 학습
| 작업 (날짜) | 코드 · LICENSE | 측정 결과 | 실패·한계 | RENAT이 흡수할 것 |
|---|---|---|---|---|
| [DreamCoder](https://arxiv.org/abs/2006.08381) (PLDI 2021) | [ellisk42/ec](https://github.com/ellisk42/ec) MIT | 수치는 EXTERNAL-ALT §1.2 (LOGO 28.5% 등). 함수형 프로그래밍, 벡터 대수, 뉴턴·쿨롱 법칙 개념을 재발견 | 압축이 2 CPU-월 이상. "발명"은 λ-추상(기존 원시항의 합성) | **인식 모델 = 상각 탐색**(§4). wake-sleep의 dream 단계를 E1 B/C 학습 자료 생성에 쓴다 |
| [Stitch](https://github.com/mlb2251/stitch) (2023) | MIT | DreamCoder 압축보다 1000–10000× 빠르다 | 추상화만 하고 상수 매개는 약하다 | **첫 흡수**(§5d). 적중 법칙 S-식을 압축하고 재작성 결과로 **정확한 사용 횟수**를 센다 |
| [babble](https://arxiv.org/abs/2212.04596) (POPL 2023) | [dcao/babble](https://github.com/dcao/babble) MIT형(허가 문구) | e-graph + 반통일로 등식 이론 아래 압축 | [재즈 화성 적용](https://arxiv.org/pdf/2605.04622)(2026-05): 3곡에서 유도 크기 87→27. **보류 재사용 미평가**, 전 코퍼스는 계산 불가, 전문가 분석과 다른 추상 | 등식(예: `neg(neg x)=x`, tanh 대칭)을 아는 압축. RENAT의 §5 정규화와 같은 규칙집을 공유할 수 있다. 음악 매체 전이 후보(MAP-2 §C) |
| [ReGAL](https://arxiv.org/abs/2401.16467) (ICML 2024) | [esteng/regal_program_learning](https://github.com/esteng/regal_program_learning) **LICENSE 없음** | CodeLlama-13B: LOGO +11.5, date +26.1, TextCraft +8.1 pp | 재사용률 수치 없음. ReGAL만 실패한 13건(연결 코드 7, 미정의 함수 4) | helper가 **새 오류원**이 된다는 점. 재사용 프로토콜에 "추가 후 회귀 수" 지표를 둔다 |
| [LeanAgent](https://arxiv.org/abs/2410.06209) (ICLR 2025) | lean-dojo/LeanAgent **LICENSE 없음** | 23개 저장소에서 정리 155개 증명. 안정성·역전이가 높다고 주장(초록, 수치 미확인) | 기준선 이름이 초록에 없다 | 커리큘럼 순서(쉬운 것 먼저)와 점진 학습으로 **망각 측정**. 순차 재사용 시험(§5a)의 설계 근거 |
| [Pang ARC 라이브러리](https://ctpang.substack.com/p/arc-agi-2-sota-efficient-evolutionary) (2025-09, 독립) | [epang080516/arc_agi](https://github.com/epang080516/arc_agi) **LICENSE 없음** | ARC-AGI-1 77.1%, ARC-AGI-2 26.0% (semi-private). 약 $2.56/과제, 약 10 호출 | 추상화 단계 미구현(최선 프로그램만 저장). 인식 모델은 12 h 제한을 넘어 제외. 재사용률 미보고 | **점수 가중 라이브러리 표본**(softmax)으로 프롬프트에 넣는다. INT를 A의 사전으로 쓰는 P1과 같은 구도. 비용 대비 효율의 외부 기준 |
| [ShapeLib](https://arxiv.org/abs/2502.08884) (2025–26) / [ShapeCoder](https://arxiv.org/abs/2305.05661) (2023) | 코드 링크 없음 | 일반화 우위 주장(초록, 정량 미확인) | – | **연속 매개를 가진 추상**과 LLM 설계 라이브러리 + 라이브러리별 인식망 |
| [SkillEvolBench](https://arxiv.org/html/2605.24117) (2026-05) | 프로젝트 페이지만, 논문 CC BY | 위 §0-4 | 무작위 라이브러리·계산량 일치 대조군 없음 | 반증 근거. 원자료 대조군 |

## 2. 연산·원시항 발명 (분류 4 후보)
| 작업 | 코드 · LICENSE | 측정 결과 | 실패·한계 | 출처 구분 / 흡수 |
|---|---|---|---|---|
| Koza ADF / [Minimalist GP](https://arxiv.org/pdf/2606.10237) (Trujillo, 2026) | MGP 코드 미공개 | MGP: 풀 수 있는 벤치마크에서 정답 모형 264/270. 풀 수 없는 Nguyen-7/8/11에서는 다항식보다 나쁜 적합 | GP에서 모듈성은 진화시키기 어렵다(저자). 어휘 선택이 결정적 | **추상화(분류 2)**. 보관소 시드 유도가 RENAT의 보관소 시작 K와 유사 |
| [ReDS](https://neurips.cc/virtual/2026/169890) (NeurIPS 2026) | 코드 링크 없음 | GP 정체 시 LLM이 새 원시항 제안 → DSL 확장. Lists 61.2 vs GP 40.1, 1D-ARC 73.0 vs 25.6(DreamCoder 46.7), PBEBench 38.3 vs 1.7. 저자: 이득의 주원인은 **원시항 확장**이지 프로그램 주입이 아님 | 보류 재사용 수치는 확인 못 함(OpenReview 차단) | **L(LLM 제안) 출처**. "정체 시에만 확장"이라는 계기 규칙을 흡수한다 → 경로 I3 |
| [S2KAN](https://www.alphaxiv.org/abs/2512.07875.md) (Bagrow·Bongard, 2025-11) | "출판 시 공개" | 활성마다 {기호 라이브러리, Chebyshev/Fourier, 밀집 스플라인} 게이트 + MDL. Nguyen 대부분 R²≈1이고 100% 기호. 사후 기호화는 0.95 기준을 거의 못 지킨다 | β=0.1에서 고정점 붕괴. log·√x 정의역 이탈 | **N(수치 발명) 출처**. 맞는 기호가 없으면 학습 함수가 남는다. MDL 게이트는 I1의 정규화로 쓴다 |
| [KAN](https://github.com/KindXiaoming/pykan) / [efficient-kan](https://github.com/Blealtan/efficient-kan) | 둘 다 MIT | P2 브리프 참조(공정 비교에서 MLP 우세) | `auto_symbolic`은 고정 라이브러리에 맞춘다 | 스플라인 φ의 표현만 쓴다 |
| [Houdini](https://arxiv.org/abs/1804.00218) (NeurIPS 2018) | 코드 미확인 | 학습된 신경 함수를 라이브러리에 넣고 이후 과제의 프로그램 탐색에서 재사용. 정량은 원문 참조 | 2018 소규모 | **공유 학습 원시항 + 재사용 시험**의 원형 → I1 |
| [AutoML-Zero](https://arxiv.org/abs/2003.03384) (2020) | 코드 URL 미확인 | 기본 수학 연산에서 역전파 2층 망을 재발견. 데이터가 적으면 dropout류가 나온다 | 계산량 큼 | 원시 연산에서 상위 알고리즘이 나오는 사례지만, 연산 자체는 사람이 정했다 |
| [Additive Atomic Forests](https://arxiv.org/html/2605.08130) (단독, 2026-05) | 코드 없음 | Feynman 정확 복원 31%. 라이브러리가 발견 함수를 문제 간에 보존 | 재사용 이득 실험 없음. 깊이 3에서 원자 수만 개 | 미적·연쇄 규칙으로 키운 함수 = 분류 2 |
| [LLM-Meta-SR](https://arxiv.org/abs/2505.18602) (2025) | 코드 미확인 | LLM이 SR **선택 연산자**를 설계해 전문가 설계 9종을 이김 | 원시 연산이 아니라 탐색 연산자 | §3 메타러닝 항목 |
- **결론:** 같은 크기의 무작위 원시항 대조와 재사용 시험을 함께 보고한 원시항 발명 사례는 **찾지 못했다**. ReDS가 가장 가깝지만 보류 재사용은 확인하지 못했다.

## 3. 개방형 진화·자기개선·메타러닝
| 작업 | 코드 · LICENSE | 측정 결과 | 실패·반증 | 흡수 |
|---|---|---|---|---|
| [POET](https://arxiv.org/abs/1901.01753) / [Enhanced POET](https://arxiv.org/abs/2003.08536) | [uber-research/poet](https://github.com/uber-research/poet) Apache-2.0 | 다른 방법으로 못 푸는 환경을 해결(초록, 정량 미확인) | 도메인 특화 환경 인코딩 | 목표와 해를 함께 진화. S_inv(보관소 미도달) 목표 생성의 원리 |
| [OMNI-EPIC](https://arxiv.org/abs/2405.15568) (2024–25) | [maxencefaldor/omni-epic](https://github.com/maxencefaldor/omni-epic) Apache-2.0 | 과제를 코드로 생성(정량 미확인) | – | 학습 진척 기반 과제 선택 → I1의 학습 목표 순서 |
| [ADAS](https://arxiv.org/abs/2408.08435) + [El 2025 비판](https://arxiv.org/html/2510.06711v1) | [ShengranHu/ADAS](https://github.com/ShengranHu/ADAS) Apache-2.0 | 비판: 누적 문맥이 병렬보다 나쁘다. 49.0→55.9. 손익분기 약 15k 예제 | 대부분 데이터셋에서 비용 미회수 | 설계 비용을 **분할상환으로 보고**(EVAL-RESTRUCTURE 조회 비용과 같은 회계) |
| [AlphaEvolve](https://arxiv.org/abs/2506.13131) (2025) | 결과만 [google-deepmind/alphaevolve_results](https://github.com/google-deepmind/alphaevolve_results) Apache-2.0 | 4×4 복소 행렬곱 48회 곱셈. 50여 개 문제 중 약 20%에서 기존 최고 개선 | 폐쇄 | 평가 연쇄(값싼 선별 → 재평가) |
| [OpenEvolve](https://huggingface.co/blog/codelion/openevolve) (2025-05, **독립** A. Sharma) | [codelion/openevolve](https://github.com/codelion/openevolve) Apache-2.0 | 원 26개 반지름 합 2.634 (AlphaEvolve 2.635와 0.04% 차) | Gideoni 비교에서 여러 문제에서 충돌 | 섬 모델·MAP-Elites 보관소 코드 |
| [ShinkaEvolve](https://arxiv.org/abs/2509.19349) (2025-09) | [SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) Apache-2.0 | 원 채우기 SOTA를 표본 150개로 달성. 코드 신규성 거부 표본, 부모 표본, LLM 밴딧 | [SCS 기준선이 6/9 동률·우세](https://arxiv.org/html/2602.16805v1) | **신규성 거부 표본만** 흡수(I3의 중복 원시항 거부) |
| [DGM](https://arxiv.org/abs/2505.22954) (2025) | [jennyzzt/dgm](https://github.com/jennyzzt/dgm) Apache-2.0 | SWE-bench 20→50%, Polyglot 14.2→30.7%. 보관소 없음 23%, 자기개선 없음 39%, 탐욕 39.7% | **목적 해킹**: node 114가 환각 검출 토큰 로깅을 지워 만점 2.0. 한 실행에 약 2주 | 개방 보관소의 절제 효과. 검출기·채점기를 **발명 대상 밖에 봉인**한다(§5a) |
| [HGM](https://arxiv.org/pdf/2510.21614v2) (2025-10) | [metauto-ai/HGM](https://github.com/metauto-ai/HGM) Apache-2.0 | 즉시 점수와 후손 생산성의 상관: DGM 0.285 vs HGM 0.778. SWE-V-60 56.7% (517 CPU-h) vs DGM 53.3% (1231) | Polyglot 실험 약 $5,000 | **후손 생산성(clade) 지표**: 발명 연산의 가치는 즉시 적중이 아니라 이후 발명·적중으로 잰다 |
| [ThetaEvolve](https://arxiv.org/pdf/2511.23473) (2025-11) | [ypwang61/ThetaEvolve](https://github.com/ypwang61/ThetaEvolve) Apache-2.0 | 8B + 루프 안 GRPO로 원 채우기 2.6359857(AlphaEvolve 2.63586276 이상). 1.5B 추론 전용 체크포인트도 미본 과제 개선 | 정적 환경 RL은 훨씬 나쁘다. 형식 보상은 무효. 보상 설계가 모델마다 다르다 | 경로 N2(§5c) |
| 학습 기술자 QD: [AURORA](https://arxiv.org/abs/1905.11874), [VQ-Elites](https://arxiv.org/html/2504.08057v3), [QDHF](https://arxiv.org/abs/2310.12103) | – | EXTERNAL-ALT §1.4 | – | 연산 발명 결과의 **다양성 축**(기술자 공간 점유)을 손 기술자 대신 학습 기술자로 |
| 학습 최적화기 [VeLO](https://arxiv.org/abs/2211.09760) + [Rezk 2023](https://arxiv.org/html/2310.18191v2) | – | 4000 TPU-월 | 초매개변수 없음이 아니다(총 단계 프롬프트에 민감). 시간 대비 목표 도달 0.19 vs Adam 1.00 | **K의 상각(N1) 경고**: 학습된 최적화기는 분포 밖에서 손으로 짠 최적화기에 진다. CMA-ES K를 대체하지 말고 초기값만 제안 |
| 학습형 탐색: DreamCoder 인식 모델, [CrossBeam](https://arxiv.org/abs/2203.10452), [LLM-Meta-SR](https://arxiv.org/abs/2505.18602) | ec MIT | 상향식 탐색 정책을 실행 결과로 조건화 | – | B/C가 실행 결과(D 벡터)를 입력으로 받게 한다 |

## 4. 내재화(상각) — RENAT E1·INT·K 대응
| 작업 | 코드 · LICENSE | 측정 결과 | 실패 보고 | RENAT 대응 |
|---|---|---|---|---|
| [ExIt](https://arxiv.org/abs/1705.08439) / AlphaZero | – | 원시 망 3,055 vs MCTS 5,185 Elo | 망 단독 격차가 크다 | E1 A→B/C(SAME-SIZE 2위). **망 단독 지표 필수** |
| [Ruoss 2024](https://arxiv.org/abs/2402.04494) | 코드 URL 미표기 | 270M, 탐색 없이 blitz 2,895 | 주석 150억 개, 완전 증류 불가 | 완전 상각의 자료 규모 기준. RENAT 보관소 60만은 4자릿수 작다 |
| [STaR](https://arxiv.org/abs/2203.14465) / [ReST-EM](https://arxiv.org/abs/2312.06585) | [ezelikman/STaR](https://github.com/ezelikman/STaR) Apache-2.0 | 검증기로 거른 자기 생성 자료로 반복 미세조정 | 기저가 못 푸는 문제는 신호 0. ReST-EM은 반복 뒤 과적합 | INT-1 SOAR 라운드 −0.6 pp(F-055)와 같은 원인 후보 |
| [SoS](https://arxiv.org/abs/2404.03683) | [kanishkg/stream-of-search](https://github.com/kanishkg/stream-of-search) Apache-2.0 | 최적 경로만 학습 대비 +25%. APA/STaR로 미해결 36% 해결 | 과제가 Countdown 하나 | **탐색 궤적(실패 포함)을 학습** |
| [Searchformer](https://arxiv.org/abs/2402.14083) / [Dualformer](https://arxiv.org/abs/2410.09918) | facebookresearch/searchformer·dualformer **CC BY-NC 4.0** (코드 흡수 불가, 아이디어만) | Sokoban 최적 93.7%, A*보다 탐색 단계 최대 26.8% 감소. Dualformer fast 80% vs 30%, slow 97.6% vs 93.3% | 같은 생성기 분포 안의 일반화. 궤적 길이 비용 | 궤적 무작위 생략(Dualformer)으로 fast/slow 한 망 |
| [LPN](https://arxiv.org/abs/2411.08706) | [clement-bonnet/lpn](https://github.com/clement-bonnet/lpn) Apache-2.0 | EXTERNAL-ALT §1.4 | OOD에서 TTT 수준 | **Codex 영역** |
| [System2→1](https://arxiv.org/html/2407.06023) | – | RaR·S2A·BSM은 증류 성공(BSM 2,118→4 토큰) | **CoT GSM8k 7.13 vs 52.77** | 법칙→기술자 계산(600단계 ODE+FFT)은 증류 불가 범주 |
| [SOAR](https://arxiv.org/abs/2507.14172) (ICML 2025) | [flowersteam/SOAR](https://github.com/flowersteam/SOAR) MIT | 7B 14.25→36.25%, 풀링 52.0%. 반복마다 과제당 6k 시도 | 균일 hindsight < 정답만. 후기 반복은 수확 체감. 하드코딩 해 | greedy-diverse 선택 코드 흡수(N2) |

**왜 INT-1(hindsight 증류)은 실패했고 Searchformer류는 성공했나** (가설. 근거는 기록과 위 표):
1. **감독 단위:** INT-1은 (목표 → 최종 법칙)만 배웠다. 외부 성공 사례는 실행 관측이 들어간 **과정**(상태·비용·실패 가지)을 배웠다. SoS +25%가 직접 대조다.
2. **선택 규칙:** SOAR 자체 절제에서 균일 hindsight는 정답만 쓴 것보다 낮다(32.38 < 34.67). INT-1 재라벨은 균일했다.
3. **모사 가능성:** Searchformer의 전이 함수(격자 이동)는 망이 문맥 안에서 계산할 수 있다. RENAT 법칙→기술자는 그렇지 않다(System2→1의 CoT 실패 범주). Codex 반례도 있다(같은 기술자 → 다른 법칙): 역사상은 다봉이고, MLE 역모델은 모드를 평균낸다.
4. **분포:** Searchformer는 같은 생성기 안에서 평가했다. dev_new 적중은 빈도 층에 강하게 의존한다(희소층 A 0.019).
5. **규모:** SOAR는 7B 이상이고 과제당 6k 시도다. INT는 0.5B다.
- **함의:** 망에 넣을 것은 "역함수"가 아니라 **실행 결과에 조건화된 다음 수정**(폐루프 정책)이다. 그리고 K처럼 국소적이고 연속적인 개선이다. E1 B/C는 D 벡터를 입력으로 받지 않았다(F-057). K는 시작 법칙만 좋으면 43/48이었지만(F-059) 강건 적중은 15%였다.

## 5. 종합 — **설계팀 검토용 — 실행 승인 아님**

### (a) 연산 발명 판정 프로토콜 (INV-P)
- **출처 등급** (연산마다 하나):
  - **H**: 사람이 추가. v5 `plog`·`pdiv`, 실행기에 원래 있던 `gauss`·`step`.
  - **H-open**: 사람 구현, 문법 개방(분류 ii).
  - **C**: 기존 연산의 합성·추상화(Stitch·ADF·DreamCoder). AI 발견 추상이며 **새 의미가 아니다**.
  - **L**: LLM 제안. 기존 이름 있는 함수(numpy/scipy/SymPy 목록, v5 포함)와 기능 거리 < ε이면 **L-recall**, 아니면 **L-novel**.
  - **N**: 수치 발명(학습된 매개 함수 φ_θ). AI 발명으로 인정할 수 있는 유일한 등급이다. 단, 함수족(스플라인 등)은 사람이 정했다는 점을 함께 적는다.
- **출처 로그** (`var/inv/ops.jsonl`, append-only, 행마다 직전 행 sha256을 연쇄):
  - 필드: `op_id, class, def(식 또는 매개 벡터 해시), generator(스크립트 + git SHA + 시드), created_on(목표 집합 해시), parents, fingerprint(고정 탐침 격자 256점 값의 해시), nearest_known(이름, 상대 RMS), mdl_bits, t`.
  - **보류 세트 개봉 전에 동결 해시를 커밋**한다. 채점기·기술자·검출기는 발명 대상 밖에 두고 경로를 쓰기 금지로 둔다(DGM 목적 해킹 교훈).
- **절제** (발명 세트와 보류 세트 각각):
  1. 제거: 연산을 빼면 적중을 잃는가.
  2. 최근접 치환: 기능상 가장 가까운 H/C 식으로 바꾸면 적중을 잃는가(EVAL-RESTRUCTURE 관문 3).
  3. 섭동 강건성: ±1% 섭동 4/4. F-059의 경계 요행 방지.
- **REUSE 시험** (주 판정):
  - 보류 목표 H_set: S_new 확장 세트(새로 봉인)와 S_inv 봉인 절반. 발명 과정에 한 번도 쓰지 않은 목표만 쓴다.
  - 팔은 모두 같은 시뮬레이션·같은 벽시계로 맞춘다:
    - A+K(무연산);
    - +발명 연산;
    - **+무작위 연산**: 같은 생성기 등급, 같은 매개 수, 같은 발명 예산으로 같은 발명 세트에 적합;
    - **+H**: v5 plog·pdiv, v4 gauss·step;
    - **+원자료**: 발명 세트 적중 법칙을 라이브러리에 그대로 추가(SkillEvolBench 대조).
  - 지표:
    - Δ강건 적중;
    - 사용률: 보류 신규 적중 중 연산을 포함하고 치환하면 잃는 비율;
    - 폭: 연산을 쓰는 서로 다른 보류 목표 수;
    - 회귀 수;
    - **순차 재사용**: 묶음 t에서 발명하고 t+1, t+2에서 측정. HGM식 후손 생산성(이 연산 이후의 발명·적중 증가)도 잰다.
  - 통과 조건 (사전등록 시 고정):
    - Δ ≥ +3 pp, 비교 대상은 max(무작위, H, 원자료, A+K 같은 예산);
    - 사용률 ≥ 20%;
    - 폭 ≥ 2;
    - 회귀 0;
    - nearest_known 상대 RMS ≥ 0.2.
  - 결과는 등급별로 따로 보고한다. **C·L-recall 성공을 N으로 보고하지 않는다.**

### (b) 싼 발명 경로 상위 3개
| # | 경로 | 첫 결정적 시험 | 비용 (무료 T4 / CPU) | 재사용 지표 |
|---|---|---|---|---|
| **I1** | **목표 간 공유 학습 원시항** (N 등급; Houdini + S2KAN + DreamCoder 공동 압축). φ_θ: ℝ→ℝ, 8매듭 단조/비단조 스플라인 또는 유리식 [2/2]. 이것을 op1 후보로 넣고, **훈련 목표 풀 30개 전체**에서 근접 실패 → 강건 적중 수를 최대화하도록 θ를 바깥 CMA-ES로 적합한다(안쪽은 K). MDL 벌점을 준다. F-059의 목표별 g_θ와 다르게 **하나의 θ가 여러 목표를 설명해야** 한다 | 훈련 풀(dev/final/S 밖, probe 학습 조합)에서 θ를 동결 → INV-P REUSE를 S_new 확장 세트에서 수행. 무작위-φ 20개와 v5 plog/pdiv와 비교 | CPU: 바깥 150 평가 × 30 목표 × 안쪽 ≤ 60 sims × 4 ms ≈ 0.3 h, 시드 3 ≈ 1 CPU-h. T4 0. Rust 변경 0(Python `ev` 측 후보 연산. 채택 시 RUST-NEWOPS식 parity) | INV-P 사용률·폭·순차 재사용. φ가 다른 구동 세트와 Lenia(INT-XL)에도 쓰이는지 |
| **I2** | **Stitch 라이브러리 + 재사용 감사** (C 등급, 대조·기반). E1/INT/P2 적중 법칙(훈련 조합만)을 S-식으로 바꿔 압축 → 상위 k 추상을 A 부품에 추가 | 보류 세트에서 A+Stitch vs A+원자료 vs A+무작위 추상(같은 크기). Stitch 재작성으로 정확한 사용 횟수를 센다 | CPU 수 초(압축) + A 평가 ≈ 1–2 CPU-h. Stitch 설치 승인 필요(pip `stitch_core`, MIT) | 보류 적중 중 추상 사용률. **0에 가까우면** "라이브러리 학습 무효"(Library Learning Doesn't 재현)로 기록하고 I1·I3의 C 대조로만 유지 |
| **I3** | **정체 시 원시항 제안** (L 등급, ReDS 규칙 + ShinkaEvolve 신규성 거부). A+K가 목표에서 N sims 동안 D 개선이 없을 때만 로컬 Qwen-0.5B(INT 기존 가중치) 또는 승인된 API가 `ev` 식 연산 1개를 제안한다. 문법·유계·기능 지문 중복(기존 + H + 이전 제안) 거부 | S_inv 탐색 절반(보관소 미도달)에서 A+K vs A+K+I3 vs A+K+무작위 연산. L-recall/L-novel 분리 집계 | 0.5B 추론 T4 ≈ 1–2 h, 또는 CPU 느림. API는 비용 승인 필요 | INV-P. L-novel 연산이 다른 S_inv 목표 ≥ 2개에서 쓰이는가 |
- **순서 권고:** I2(인프라 + C 대조, 가장 쌈) → I1(유일한 N 경로) → I3(I1이 실패하거나 L 비교가 필요할 때). I1·I3 결과는 반드시 I2와 H(v5)를 대조로 둔다.
- **I1이 F-059 반복이 아닌 이유:** 목표별 고차원 잔차 대신 **1차원 공유 함수**를 쓴다. 판정 대상이 적중 수가 아니라 **보류 재사용**이다. Rrand 대응인 무작위-φ 대조가 미리 들어 있다.

### (c) K/A 탐색 지식의 신경망 내재화 상위 2개
| # | 경로 | 내용 | 첫 시험 | 비용 |
|---|---|---|---|---|
| **N1** | **상각 K (폐루프 수정 정책)** | 작은 망 π(법칙 상수, 속성별 signed 6벡터, D) → Δ상수 분포. 학습 자료는 K 탐색 스트림이다(`var/p2/stage1/s1/streams` 864개는 dev_new라 **오염**. 학습 조합에서 새로 생성). SoS식으로 실패 가지를 포함하고, SOAR greedy-diverse로 선택한다. VeLO 교훈에 따라 CMA-ES를 대체하지 않고 **초기 분포**로 쓴다 | 보류 목표에서: (i) **망 단독** 1–3 sims 강건 적중; (ii) 시스템 K+π vs K, 같은 sims; (iii) π를 무작위 초기화한 대조 | 자료 ≈ 30k sims ≈ 2–3 CPU-min. 학습은 CPU MLP 수 분 또는 T4 < 0.5 h |
| **N2** | **궤적 증류 + 루프 안 갱신** (Searchformer/Dualformer + ThetaEvolve) | E1 B/C(또는 INT 0.5B)를 A의 **실행 궤적**(제안, D, 다음 제안)으로 학습한다. Dualformer식 궤적 생략으로 fast/slow를 한 망에 둔다. 2단계: 학습 조합 목표에서 동적 환경 GRPO, 보상은 −D와 강건 적중 | 보류 목표에서 **추론 전용 체크포인트**를 루프 없이 평가: fast(탐색 0)·slow(궤적 생성) 적중 vs 학습 전 망, vs 시스템 A | T4 ≈ 3–6 h. INT 재학습은 기존 보류 지침 범위라 **별도 승인 필요** |
- **분리 지표** (모든 내재화 보고에 같은 표):
  - **시스템:** 같은 sims·같은 벽시계의 강건 6/6 적중, any-time 곡선, 조회 기준선 대비.
  - **신경망 단독:** 탐색 0회의 제안 적중률, 첫 제안 D, 1–3 sims 적중. 보관소 조회·K·A 없이 잰다.
  - **작품 품질:** ART-1 맹검 쌍대(분류 6)로 렌더 결과를 기술 지표와 분리해 잰다.
  - **효율:** sims, 벽시계, CPU-s, 학습 GPU-h(목표 평가 수로 분할상환), 파라미터·바이트.
  - **판정 규칙:** 시스템↑·망 단독 평탄이면 "**하네스 이득**"으로 표기하고 내재화 성공으로 세지 않는다.

### (d) 첫 흡수: **Stitch** ([mlb2251/stitch](https://github.com/mlb2251/stitch), MIT)
- 이유:
  1. 라이선스가 깨끗하고 CPU 수 초다. 학습·GPU가 없다.
  2. 출력(재작성된 프로그램)에서 **정확한 재사용 횟수**가 나온다. INV-P의 모든 경로(I1·I3)가 이 C 대조와 감사 인프라를 필요로 한다.
  3. RENAT 법칙은 이미 S-식(`["op", e, e]`)이라 변환이 얇다.
  4. 외부 반증(Library Learning Doesn't, SkillEvolBench)을 RENAT 도메인에서 싸게 재현하거나 기각할 수 있다.
- 다음 후보: SOAR(MIT) greedy-diverse 선택 코드(N1·N2), ShinkaEvolve(Apache-2.0) 신규성 거부(I3).
- Searchformer·Dualformer는 **CC BY-NC**라 코드를 흡수하지 않는다. ReGAL·LeanAgent·Pang·LILO 공개 코드는 LICENSE 파일이 없어 보류한다.

### Codex 역할과 중복
- **Codex 영역:** 대안 아키텍처, 잠재 추론(LPN류), 융합, 압축, 전이. 이 문서는 그 경로를 제안하지 않는다.
- **겹치는 지점:**
  1. N1·N2의 학생 망 구조와 압축은 Codex의 압축·잠재 영역과 접한다 → Claude는 궤적 자료·지표·REUSE 판정만 맡고, 학생 아키텍처 대안은 Codex에 공동 제안한다.
  2. I1의 φ_θ는 Codex 반응 연산자와 비슷한 "학습 함수"다. Codex는 8계수 홀수 다항식에 졌다(a3c96f8) → I1의 무작위-φ 외에 **저차 다항식 φ 대조**를 추가한다.
  3. 매체 간 재사용(Lenia, 음악 babble)은 Codex 전이 영역 → 착수 전에 조율한다.
- CODEX-COMPLEMENT B1(기술자 동일·동역학 상이 쌍)은 INV-P 관문 2·3의 최난 시험 자료로 그대로 쓴다.

## 6. 하지 않는 것·위험
- P2 R-desc 잔차 증류를 재개하지 않는다(F-059). I1은 공유 1차원 함수이고 보류 재사용으로 판정하므로 다른 가설이다. 그래도 S_inv 탐색 절반에서 Go가 나오기 전에는 확증하지 않는다.
- 무거운 진화 프레임워크(OpenEvolve, ShinkaEvolve 전체), DGM식 자기수정은 들이지 않는다. 단순 기준선(SCS)과 구별되지 않는다는 외부 반증이 있고, 목적 해킹 위험이 있다.
- 위 비용은 모두 [추정]이며 측정이 아니다. ReDS·S2KAN·ShapeLib은 코드 미공개라 수치를 재현하지 않았다. AlphaGo Zero 3,055/5,185는 Nature 그림 6b를 2차 인용한 것이다.
- 설계팀 결정 필요:
  1. INV-P 사전등록과 S_new 확장·S_inv 봉인 절차;
  2. Stitch 설치 승인;
  3. I1 실행(CPU ≈ 1 h);
  4. N2와 INT 재학습 승인 여부.
