# 기술 포트폴리오 — 많은 능력, 적은 시스템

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
