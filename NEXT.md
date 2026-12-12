# 현재 작업 — 외부 성과 흡수 우선 (2026-12-12)

현재 사용자 지시 및 [AGENTS.md](AGENTS.md)를 우선 적용한다. 작업 브랜치에 없는 최신 문서는 [main의 NEXT.md](https://github.com/ronarkim-max/RENAT-AI/blob/main/NEXT.md) 및 [기술 포트폴리오](https://github.com/ronarkim-max/RENAT-AI/blob/main/research/development-plan/TECHNOLOGY_PORTFOLIO.md)에서 확인한다. 기존 직접 연구가 공개 성과로 해결 가능한지 다음 안전한 작업 경계에서 재평가하고, 외부 코드·모델·데이터·레시피 및 이미 결합된 구현을 실제 흡수·개조하는 작업을 우선한다. 새로운 계획 작성에 그치지 말고 실제 구현·작품·신경망 능력의 개선을 검증한다. 기존 실험·로컬 변경·체크포인트·잠금·권리·승인 범위 유지. 정책 확인을 위해 main 전체를 병합하거나 작업을 초기화하지 않는다.

## 이전 세션 작업 브리프 (역사적 기록; 현재 지시 우선)

# 현재 작업 — 2026-12-09

이 파일은 세션용 작업 브리프다. 새 사용자 요청이 우선하며, 완료 후 실제 증거에 따라 갱신한다. 상세 명세를 복사하지 않는다.

## 목표
현재 Genesis와 Table의 실제 진행 상황을 확인한 뒤, 독립 로컬 창작 지능의 성능 검증을 전진시킨다. 이번 변경의 핵심은 프론티어 초월과 변혁적 창의성을 실제 작품에서 검증하는 것이다.

## 이번 작업에서 원하는 결과
- 현행 브랜치/테스트/공통 계약/장비를 확인하고 P0~P5에서 다음 미완료·차단되지 않은 수직 과제를 선택한다.
- 현재 기준선과 비교 가능한 작은 실제 실행 또는 작품 실험을 수행한다. 창작 단계가 가능하면 동일 브리프에서 기존 규칙 기반 후보와 새 표현 규칙 후보를 비교한다.
- 실행 결과, 관측 근거, 실패, 재현 방법 및 다음 가장 가치 있는 작업을 남긴다. 기준선·권리·잠금 평가·비용 조건을 유지한다. 프론티어 비교 또는 전문가 평가가 불가능하면 미측정이라고 명시한다.

## 참조
[로드맵](ROADMAP.md), [FC-02 실행](research/development-plan/FRONTIER_EXECUTION.md), [TC-01 창의성 연구](research/development-plan/TRANSFORMATIONAL_CREATIVITY.md). 작업과 관련된 부분만 읽는다. 알고리즘 선택, 세부 설계, 실험 순서는 현장 증거에 따라 결정한다.

## 조사된 기술 후보 — 설계의 출발점, 의무 목록 아님
- 창의성: Transformational Search(표현 규칙 변경), Novelty Search(새 행동 탐색), Quality-Diversity/MAP-Elites(다양한 우수 후보), open-ended learning, 미학적 선호 학습.
- 교사 초월·지속 학습: 다중 교사 증류, SFT/QLoRA, replay, on-policy/self-distillation, RLVR/GRPO(검증 가능한 보상에 한함), selective rebase, test-time scaling, 자체 발견의 학습.
- 표현·실험: 프로그램/그래프 합성, DreamCoder, DDSP/미분 가능 DSP·물리 역설계, TTT-Discover/GEPA, Soft Thinking/COCONUT/Huginn 등 잠재 추론.
- 로컬 효율: 양자화/ternary, 희소·MoE 연산, CPU/GPU 분산 적재, llama.cpp 및 학습 메모리 최적화.
전체 후보와 원리/출처 출발점은 [기술 포트폴리오](research/development-plan/TECHNOLOGY_PORTFOLIO.md), [FC-02](research/development-plan/FRONTIER_EXECUTION.md), [TC-01](research/development-plan/TRANSFORMATIONAL_CREATIVITY.md), [잠재 추론](research/development-plan/LATENT_REASONING.md) 참조. 해당 기술의 실제 원문·권리·호환성·이점을 직접 확인하고, 더 나은 방법이 있으면 대체한다. 조사 후보는 검증된 RENAT 성과가 아니다.

## 상태
**인수인계(2026-12-09):** 현재 브랜치·실측·미완료·다음 작업 순서는 [HANDOFF.md](HANDOFF.md)를 먼저 본다. 요약: Genesis 코드는 `genesis/lce-01`(7ecfbeb)과 `claude/lce-01-draft2`(8782362) 두 갈래이며 통합이 첫 작업이다. L2 합성 통과 0건, Bolt 74B PC 실측 6–9.5 tok/s, 두 로컬 모델 Bench V2 모두 null 기준선 미만.

TC-01은 연구 계획만 반영된 상태다. 본 문서 정리에서 코드 실행·훈련·장비 검증은 하지 않았다. 기존 브랜치 진행을 확인하기 전 새 구현/완료를 가정하지 않는다. 새로운 유료 자원 승인 없음.
