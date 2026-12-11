# 현재 작업 — 2026-12-11

이 파일은 세션용 작업 브리프다. 새 사용자 요청이 우선하며, 완료 후 실제 증거에 따라 갱신한다. 상세 명세를 복사하지 않는다.

## 목표
현재 Genesis와 Table의 실제 진행 상황을 확인한 뒤, 독립 로컬 창작 지능의 성능 검증을 전진시킨다. 이번 변경의 핵심은 프론티어 초월과 변혁적 창의성을 실제 작품에서 검증하는 것이다.

## 최신 우선 연구 — 실행 경험 기반 FC-02 × TC-01
[실행 개편 명세](research/development-plan/FRONTIER_EXECUTION.md#2026-12-11--실행-경험-기반-지능-발전-fc-02--tc-01)를 기준으로, 실제 진행 브랜치와 로컬 작업을 확인하고 미완료 과제부터 이어간다. T3 seeded-search/GBNF 및 TC 후속 결과가 있으면 우선 읽는다. 기존 Creative World/Experience를 활용하여 실패→관측→수정→검증 궤적 학습과 최종답 SFT/무학습 대조를 검증하고, FC/TC의 발견-학습-발견 가속 및 분리 adapter의 복합 과제 전이를 시험한다. 대규모 RL/로짓 증류/MoE는 선행 증거·자원/권리 충족 이후. 기존 제품/작품 우선순위는 유지.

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
원격 integration-01 (https://github.com/ronarkim-max/RENAT-AI/commit/86a43044c7c46cdd41672b77889d32cec7f308eb)에는 12/11 T1e/T2/T3/라우팅 및 TC 라이브러리/연산 실험이 기록되어 있다. 결과·한계는 위 실행 명세 참조. 현재 로컬 HEAD/미푸시, 신규 실험, PC 실측은 미확인. 이번 main 문서 개편은 코드/학습 완료가 아니다. 새로운 유료 자원 승인 없음.
