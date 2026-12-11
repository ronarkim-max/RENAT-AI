# 기술 포트폴리오 — 많은 능력, 적은 시스템

## 현행 최상위 방법론 — 외부 성과 우선 (2026-12-11)

사용자 최신 방향. 이 절은 이전의 '원리를 배우고 직접 구현' 일률 강제와 자체 신규 연구 우선 해석을 대체한다. AI의 목표·권리·안전·독립성·Table 공동 계약은 유지한다. 기술 설치/학습/비용 승인은 별개.

### 목적
- 공개되고 사용 허용된 연구, 실험 데이터, 실패, 코드, 모델, 가중치, 어댑터, 데이터셋, 레시피, **이미 결합한 기술의 연구와 통합 구현**을 최대 흡수한다. 직접 연구/개발/학습 비용과 시간을 최소화하고 품질·발전 속도·성공 가능성을 높인다.
- RENAT은 단순 API 라우터나 외부 모델 집합이 아니라 기술·의미·상태·실행·필요한 가중치와 표현의 실질적 융합을 추구하는 단일 창작 지능이다. 독립 실행/파생 모델(L1~L3)과 외부 기반 가중치에 의존하지 않는 자체 초기화·학습 기반(L4~L5)을 구분. 최종 독자 가중치·아키텍처 목표 유지; 외부 지식 학습 자체는 독립성과 양립하며 파생 계보는 숨기지 않는다.
- 동시대 프론티어 대비 예술 창작·초학제 원리 전이·발명·인과 추론·실제 전문 작품의 우위 확보/회복·확대. 신경망 자체와 전체 시스템을 각각 검증. 시스템 우위로 신경망 목표를 대체하지 않는다.
- 극단적인 경량화·지능 압축은 핵심 목표. 개인 GPU에서 돌아가는 수준을 넘어, 동등 품질의 총 메모리/연산/에너지/시간을 기존 공개 기술의 Pareto 경계보다 낮추고 동일 자원에서 지능을 높이는 도전. 역사적 한계 돌파는 목표이지 달성/특정 압축률 보장이 아니다.
- 논문 수, 직접 구현량, 실험 횟수, 모델 크기나 압축률 하나는 목표가 아니다. ICP/VEP 및 기존 4계층·L0~L5·G0~G6·P0~P5 유지.

### 조사 범위
학계·기업 원문·공식 카드·서베이와 개인·독립 개발자·소규모 연구팀의 공개 자료를 같이 찾는다. arXiv/OpenReview/proceedings, GitHub(포크/PR/issue/커밋/릴리스/벤치/실패), Hugging Face(모델/데이터/Space/토론), r/LocalLLaMA 등 공개 커뮤니티, X, 공개 Discord 기술 토론, Nous Research/EleutherAI 등 독립 커뮤니티를 탐색 출발점으로 삼는다. 유명하지 않아도 실제 코드/가중치/재현 로그·조건·비용·라이선스가 있는 기술을 적극 발굴. 발표/수정/이용 가능일, 버전, 근거 수준을 구분하며 최신과 오래된 유효 연구, 실패와 반례를 함께 찾는다. 비주류/커뮤니티 주장은 발굴 신호이지 검증된 사실이 아님. 공개 접근 및 허용 재사용만; 비공개 자료 유출, 약관 우회, 숨겨진 추론/로짓 추출, 권리 불명 학습·외부 전송 금지.

### 기술 조합까지 조사하는 절차
1. 기존 RENAT 기록에서 목표·병목·자원/권리/공통 계약을 확인.
2. A/B 개별 기술의 연구·실험·실패, A+B 및 유사 기술의 결합, A+B+C 등 더 나은 대안, 적용 순서·부작용·정밀도·훈련/추론 설정을 조사.
3. 이미 공개된 통합 코드·pretrained/merged/distilled weights·adapter·데이터·평가·학습 레시피·독립 재현을 찾는다. 미발견은 조사 범위 내 판단이지 세상에 없다는 증명이 아님.
4. RENAT 적용 조건/격차(모델·토크나이저·IR·가족·GPU/CPU/RAM·비용·권리·유지보수·독립성)를 비교.
5. 적법한 기존 통합 결과 재사용 → 부분 개조 → 검증된 결합 → 필요한 지능 내재화 → 핵심 의존성/효율에 필요한 독자 구현 → 정말 미해결인 고유 연구 순으로 가장 비용 효율적인 방식 선택. 단순 작업에 과도한 조사 양식 강제 금지.
6. 외부 실험으로 결정 가능한 것은 불필요하게 재실험하지 않는다. 도메인/환경/결합 적합성·실제 품질·안전·권리·독립성·회귀 검증은 필요. 선행 근거로 해결되지 않는 잔여 문제가 있을 때만 자체 가설·최소 비용·중단 조건 기록.

### 흡수와 계승
문서·레시피, 코드·라이브러리, 모델·가중치, 데이터·실행 궤적, 검증기·실패 지식을 적합한 형태로 축적한다. 검색/결정론으로 충분한 지식과 신경망에 내재화해야 할 창작·일반화 능력을 구분. Second Brain(원본)→LLM Wiki(조건·근거·반례)→Third Brain(기술 연결)→Dreaming(실패/전이·결합 후보), 기존 Experience/Experiment/Release·source-register/findings를 이용. 새 DB/서비스/에이전트 조직 금지. 비호환 텐서 무검증 이식 금지. 외부 성과를 가져오는 활동이 자원의 압도적 다수를 차지하게 하되 85/10/5 등 고정 비율은 검증된 값이 아니므로 강제하지 않는다. 기록은 URL/리비전/날짜, 비교 조건·효과·실패·비용, 공개 산출물/권리, 결합 근거, RENAT 적용/보류/기각, 필요한 최소 확인으로 충분.

### 우선 조사할 개별/결합 후보 (효과·존재·호환성 확인 전 채택 확정 아님)
| 병목 | 조사 범위 |
|---|---|
| 계획 유효성 | 타입/스코프/심볼 제약, typed DSL/IR·incremental decoding, constrained decoding+SFT, action/delta patch+실행 진단. [PLDI 2025 타입 제약 연구](https://arxiv.org/abs/2504.09246)부터. |
| 학습 수율/복구 | 검증 합성 데이터+실행 피드백, trajectory SFT, curriculum/rejection sampling, 기존 공개 레시피·실패 데이터. |
| 망각/간섭 | QLoRA+continual learning/replay/정규화, adapter routing/composition/merging·task vectors, 능력별 전이. |
| 창작 발명 | DreamCoder/library learning+neural synthesis/QD/Expert Iteration, open-ended learning·operator discovery, 예술·DSP/물리 역설계. |
| 극한 경량화 | 양자화+증류+pruning/저랭크/희소화, MoE expert streaming/cache+혼합 정밀도+CPU/GPU/SSD, KV 압축+speculative/MTP/adaptive compute·커널, quantization-aware distillation/training. Bonsai/ternary/BitNet 등 최신 공개·독립 구현. |
| 미래 구조 | 연속 잠재 추론/cross-model·adapter latent communication+표현 정렬/증류, 공통 다매체 표현, upcycling/독자 기반 공개 연구·가중치·레시피. 직접 고비용 연구 대기. |
| 실제 창작/인간 증진 | 이미 결합된 창작 엔진·도구 전이, 생성 UI/조작 축, 멀티모달 program synthesis, 시공간 인과 및 인간 블라인드 전문 평가. |

### 채택
현장 병목 중심 활성 작업, 저비용 외부 추적 후보, 근거/자원 대기, 현 조건 기각을 구분. 기술 묶음의 추가 이득 및 상호작용은 필요한 최소 비교로 확인하고 중복 상시 경로를 운영하지 않는다. 신경망/동일 하네스/제품/작품 우위, 학습·압축 효율, 추격 비용·시간 및 공개 Pareto 기준 비교를 분리. [FC-02](FRONTIER_EXECUTION.md), [하드웨어](../../HARDWARE.md), [평가](../../EVALUATION.md), [NEXT](../../NEXT.md).

## MAI 환경 기반 학습 (2026-12-11)
공개 근거: [MAI Code 2/Flash model card, 2026-11-17, §1](https://microsoft.ai/pdf/MAI-Code-2-And-MAI-Code-2-Flash-Model-Card.pdf) — 제품과 같은 Copilot CLI/VS Code 하네스에서 RL, Flash의 자체 교사 로짓 증류 사전학습, 희소 MoE/가변 추론량. [Flash data card §1.3.6–1.3.7](https://microsoft.ai/pdf/MAI-Code-2-Flash-Data-Card.pdf) — 약 53.7만 과제, 510만 완료 정책 rollout을 포함한 합성 후학습 데이터. 이는 모든 rollout이 성공하거나 궤적 SFT에 사용됐다는 뜻이 아니다. [Hill-climbing, 2026-07-23](https://microsoft.ai/news/hill-climbing-mai-models-for-github-copilot-and-excel/) — 데이터/모델/하네스 반복 개선 및 실제 환경 특화 사례. [MAI Code 2 공개 설명](https://microsoft.ai/news/introducing-mai-code-2-and-mai-code-2-flash/). MAI Code 2.1의 별도 세부 학습법 및 성능 향상의 인과는 미확인. Flash 12B active/398B total, 직접 복제/개인 GPU 훈련 가정 금지.
RENAT 적용: 실행 환경 재사용, 검증된 궤적/오류 수정, 독립 평가 hill climbing, 발견 기반 학습, 적응 추론. 로짓 증류/온라인 RL/MoE는 권리·호환성·비용·실측 병목 충족 시만. [실행 명세](FRONTIER_EXECUTION.md#2026-12-11--실행-경험-기반-지능-발전-fc-02--tc-01). 외부 모델 출력/가중치 사용권 별도 확인; 공개 연구 원리를 독자 구현한다.

## 현행 기술 채택 기준
[HARDWARE](../../HARDWARE.md), [LEARNING](../../LEARNING.md), [공동 AQB](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ARTISTIC_QUALITY_BENCHMARK.md) 적용. DDSP 및 미분 가능 물리/그래픽스 역설계는 후보, 전체 엔진 강제 금지. 양자화·압축·학습·추론 기법은 결합 이득을 동일 예산과 ablation으로 검증, 고비용 구조 연구 유보 및 저비용 독립 실험 허용. 새 상시 서비스 금지.

---


도입은 기능별 한 개의 기본 경로로 제한하되 후보 연구는 넓게 유지. 공식 자료·리비전·권리·실측을 검증하기 전 아래 기술을 설치/완료했다고 보고하지 않는다. 기존 조사에서 제시된 세부 성능 수치는 자체 재현되지 않았으므로 이 문서에서 보장하지 않는다.

| 능력 | 통합 위치 | 기본 경로 | 경쟁/확장 후보 | 채택 게이트 |
|---|---|---|---|---|
| 모델 지능 | Core | Nemotron Bolt 74B 첫 후보 | 적법한 Qwen 27/35B, Flash-Next, Edge0, GPT-OSS, Super VL | G1 창작/도구/일반화/학습/권리 |
| 창작 탐색 | Core/World | 구조 후보 + 실제 검증기 | MAP-Elites, TTT-Discover, DSPy/GEPA | 같은 예산에서 실행 품질/다양성 개선 |
| 멀티모달 | World | UCR+기존 렌더/솔버, 기본 VLM | 오디오·공간 인코더, 직접 생성 헤드 | 관측 오류/창작 품질 병목 확인 |
| 기억 | Experience | 기존 네 지식 역할+manifest | 학습형 기억/Engram | 검색 대조 및 회귀 |
| 지속 학습 | Evolution | SFT/LoRA+replay | Sleep, SEAL, DPO, RLVR, CPT | 가중치 내재화 효과/권리/일반화 |
| 연구 자동화 | Evolution | 고정 예산 실험 러너 | AutoResearch, 진화 탐색 | 동일 예산 재현 개선, 평가기 보호 |
| 가중치 공학 | Evolution | 호환 어댑터/병합 | MergeKit, task vectors, EasyEdit, DUME, Upcycling | 호환성 및 회귀, 구조 이점 |
| 저비용 학습 | Compute | 공식 NeMo/PEFT 학습 경로 | QLoRA, Unsloth, KT-FT, GaLore, APOLLO | 정확한 architecture/GPU 호환 및 메모리·시간 실측 |
| 로컬 추론 | Compute | 공식 모델 런타임/llama.cpp | Strata, NInfer, QEngine, DS4, TierStream, MoE cache | 정확한 모델·정밀도·품질·자원 비교 |
| 압缩 | Compute | 공식 quant 및 MTP 지원 확인 | Bonsai/ternary/BitNet, Star Elastic, Latent MoE | 품질 비열등 및 실제 이점 |
| 독자 기반 | Core/Evolution | 작은 자체 아키텍처 실험 | OLMo, nanoGPT speedrun, Parameter Golf, DiLoCo | G6 적법 데이터/컴퓨트/품질 |

연구 참조 시작점(정확한 리비전과 호환성 재확인): https://github.com/noonghunna/club-3090 ; https://github.com/alesha-pro/inference-optimization-playbook ; https://github.com/kvcache-ai/ktransformers ; https://github.com/ggml-org/llama.cpp ; https://github.com/unslothai/unsloth ; https://github.com/arcee-ai/mergekit ; https://github.com/zjunlp/EasyEdit ; https://github.com/karpathy/autoresearch ; https://github.com/Continual-Intelligence/SEAL ; https://github.com/test-time-training/discover ; https://github.com/openai/parameter-golf ; https://github.com/KellerJordan/modded-nanogpt ; https://allenai.org/olmo . Sleep 논문 제목 Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories, 공식 논문 및 구현 재확인 후 실험. 기타 개인 저장소/모델 카드/커뮤니티 실측은 출처 레지스트리에 검증 결과 기록.
검열 제거 자체는 성능/창의성 근거가 아니며 도입 목적에서 제외. 권리 불명 교사 증류/가중치·출처 불명 실행 파일 사용 금지. 신기술은 별도 상시 시스템 대신 기존 계약의 선택적 구현으로 평가. 경쟁 후보가 탈락해도 근거와 재검토 조건을 보존한다.

## 신규 우선 연구 — Hybrid Latent Reasoning
사용자 승인 2026-12-04. 기존 언어 추론을 제거하지 않고 잠재 표현의 선택적 반복 처리와 언어 추론을 결합하는 연구. Soft Thinking, LRT를 우선 소규모 비교; COCONUT 및 Huginn은 대조 연구. 공통 멀티모달 표현은 장기 후보. 전체 아키텍처 교체 또는 능력 향상은 미승인·미검증. 상세: [LATENT_REASONING](LATENT_REASONING.md). Absolute Zero/POET는 이번 신규 우선 연구에서 제외하며 기존 자율 연구 체계의 보조 참고로만 유지.

## 2026-12-05 LCE 원리 선별 후보
[Capability Synthesis](../../CAPABILITY_SYNTHESIS.md)의 ToolMaker/ToolRosella, Repo2Run/Graph2Env, FuncNodes/magicgui, ChopChop/llguidance, Incant Audio/Faust, FMI, ToolArena/Hypothesis/EvolveTool-Bench, DreamCoder는 원리 연구 후보. 외부 에이전트 프레임워크 다중 설치 금지, 기존 공통 계약/실행기/기억에 흡수. 원문·권리·버전·실제 비교 이점 검증 전 도입/성능 확정 금지. LCE-001로 효과 검증.
