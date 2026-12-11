# RENAT AI — Capability Synthesis & Learning

## 2026-12-11 — 개발 연구의 재사용 원칙
외부 공개 구현·이미 통합된 연구를 조사하고 권리/성능/의존성/보안/공통 계약에 맞으면 재사용·개조할 수 있다. 연구 개발 방법론과 제품 런타임은 구분: 이 지시는 Table A/B/C/D 순서·설치/승인·독립 실행·정본/pin·실시간 안전을 변경하지 않는다. AI가 창작 중 기능 연구·합성·실행·검증의 단일 주체이며 일반 도구는 손발이다. 원리만 참고하고 모든 AI 코드를 다시 작성해야 한다는 해석은 대체. [현행 정책](research/development-plan/TECHNOLOGY_PORTFOLIO.md#현행-최상위-방법론--외부-성과-우선-2026-12-11).

## 현행 공동 실행 계약 및 합성 경로
[2026-12-06 공동 결정](research/decisions.md) 적용. 현행 정책 우선; 문서 명세이며 실측 완료가 아니다.
[최신 LCE-01 정본](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/LIVE_CREATIVE_EXTENSIBILITY.md), [3-core/Override](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ARCHITECTURE.md), [P0~P5](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ROADMAP.md). A 재조합/B 제한 코드·수식·셰이더·DSP 우선; 결정론적 schema/컴파일러 검사→격리 실행·관측→모델 국소 수정→재검증. C 외부 의존성/D 신규 연구는 A/B 부적합 근거, 기존 명시 승인 범위 및 자원·공급망·권리·재시도 상한 확인. 초기 최대 2회 자동 수정/총 3회 시도는 검증할 정책 후보, 별도 승인으로 확대 가능. 초과/실패시 중단·격리/rollback·정본/출력 보존·대체안, 미검증 코드 실시간 투입 금지. 기존 시간 목표는 역사적 연구 가설, SLA/완료 보장 아님. 경로별 cold/warm/성숙도/실패 실측.
AI는 pin 보호 해제/무단 재바인딩 불가. 불명/충돌 시 기존 유효 revision과 보호 수정/출력 보존 및 명시적 충돌 대기 후보. P0 안전/공통 계약, P1 AI 없는 A 기본 루프, P2 실제 창작 요구 기반 본격 합성. L0~L5는 성숙도, 현행 일정은 P 기준. 공통 계약 pin/fixture 양쪽 검증 필요; 현재 문서 참조 갱신은 구현 프로토콜 승격 아님.

---

2026-12-05 · D-LCE-2026-12-05 · 사용자 승인 방향, 구현/학습/실측 미완료.
이전 계약 참조(역사): [Table V2 LCE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md) (Table 커밋 4bba523, 고정 참조). Table의 공통 ABI/Typed IR/UCR, module schema, UI/transaction/verification을 단일 계약으로 사용한다. 계약 업데이트는 두 저장소에서 버전/호환 fixture와 함께 조율한다. 이 문서는 AI 특화 책임만 정의하고 공통 계약을 복제하지 않는다.

## 기존 Genesis 4계층에 흡수
- Intelligence Core: 단일 적응형 Capability Synthesis Loop. 의도 대화, 기존 능력/학술·기술 탐색, 선택, 코드/명세 합성, 실행 관측 기반 수정, 미학적 공동 창작. 별도 상시 에이전트 조직·라우터·하네스 금지. 외부 교사/모델은 필요한 경우에만 선택적 지원, 권리·비용·외부 전송 승인과 모델 독립화 적용.
- Creative World: 동일 Creative IR/UCR, Table Module Protocol, typed capability, project/revision, state/time/units. Table에서는 편집·실행 상태의 정본을 Table이 유지하며 standalone은 동일 계약 및 fixture로 로컬 실행한다. 기존 Code Mode/CLI/API/MCP는 같은 도구/트랜잭션 표면. 새 UI 엔진/데이터 버스/스케줄러 중복 금지.
- Experience & Evolution: 동일 Experience/Second Brain/Third Brain/LLM Wiki/Dreaming으로 성공·실패·실행 로그/테스트·사용자 편집/권리·비용/모델 출처 기록. 도구 재사용→공통 패턴 추상화→권리/품질 검증 데이터→별도 격리 가중치 학습. 실제 가중치 향상은 retrieval-only 대조 및 미지 분야 holdout으로 검증.
- Adaptive Compute: 가장 작은 충분한 추론/실행 경로, 문서·API 검색/캐싱, 구조 제약, 제한된 실행-수정, 변경분 검증. 결정론적 연산·설치·빌드·검증은 실행 도구에 위임. 비동기 AI와 실시간 DSP 분리. 소형 로컬/주력 후보/선택적 클라우드 도움의 능력을 분리 측정. 기존 Clean Start·기반 모델 결정·Progressive Model Independence 유지.

## 실행 루프와 사용자 경험
대화로 창작 의도/열린 선택/권한/시간 예산 확인 → 기존 registry/기억 검색 → A 재조합 / B 직접 수식·코드·DSP / C 외부 기술 흡수 / D 신규 연구 중 AI 선택 → 문서/실제 API 조사(서명만으로 의미 추정 금지) → 격리 작업 공간, 승인된 설치 및 lock → adapter+module manifest+검증 코드 → 실행 및 실제 출력 비교 → preview/creative-ready → Table typed transaction stage/commit → 사용자 직접 편집 및 추가 요청 → trace/경험 기록.
예시: 곡선과 메시 연산을 조합해 절차적 형상을 만들고, 반지름·감김 수를 Table의 파라미터 및 노브에 바인딩한다. 실제 출력과 재열기를 확인한 뒤 사용자 요청에 따라 전문 리토폴로지 라이브러리를 별도 모듈로 검증한다. 신경 동역학·EEG는 선택적 작품 연구 사례이며 필수 제품 기능에서 제외한다. 임의의 작품 요구를 고정 예제로 처리하지 않는다.
AI에게 주어지는 최소 도구 능력: inspect/search/docs, bounded sandbox install/build/exec/test, inspect actual schema/API, propose module/graph diff, stage/commit/rollback, observe/render/measure, record experience. 도구명/스키마는 실제 기존 ABI 감사 후 정한다. 모든 변경은 같은 revision/권한/예산/취소 계약. 모듈은 AI 없어도 실행·편집·저장/재현 가능.

## 연구에서 원리만 선별 (전부 설치하지 않음)
ToolMaker/ToolRosella: 저장소→실행 도구 및 오류 기반 수정. Repo2Run/Graph2Env: 환경 구축/복구. FuncNodes/magicgui: 타입·함수 introspection→공통 명세/UI. ChopChop/llguidance: 생성 단계 문법/타입 제약, 잘못된 선택 감소. Incant Audio/Faust: DSP 프로그램 합성과 JIT 후보. FMI: 시간/상태 계약 참고. ToolArena/Hypothesis/EvolveTool-Bench: 독립 실행·property·회귀 평가. DreamCoder: 반복 프로그램에서 추상화 및 라이브러리 학습. 실제 도입은 원문·라이선스/버전·가용성·실측 이점 확인 후. 외부 에이전트 프레임워크는 기본 의존 금지. 후보 목록은 구현 완료나 설치 권한이 아니다.
기술 연구 소스 후보: https://github.com/KatherLab/ToolMaker ; https://github.com/KatherLab/ToolArena ; https://github.com/bytedance/Repo2Run ; https://github.com/guidance-ai/llguidance ; https://pyapp-kit.github.io/magicgui/ ; https://faust.grame.fr/ ; https://github.com/HypothesisWorks/hypothesis ; https://arxiv.org/abs/2006.08381 . 각 후보의 실제 최신 버전/권리는 검증 전 미확정.

## 공동 구현 순서
기존 Genesis G0~G6를 유지한다. G0/G2에서 Table L0~L2(공통 계약/기본 노드화/실제 AI 자동 통합) 우선 수직 검증; G1 자원 확보와 병행. G2에서 L3~L4(멀티레이트, 직접 편집, 오류/rollback, unseen domain)와 standalone/Table 재현. G3/G4에서 L5(재사용/추상화와 가중치 학습 평가), G5는 측정된 추론·통합 병목에 한해 최적화. G6 독자 초기화 목표 보존. 구현은 현재 Genesis 현행 계약 및 clean-start 방식 준수; 기존 branches/증거 삭제 금지. 모델 크기/가용성은 G1 결정으로 유지한다.

## 평가 — LCE-001 공동 시험
미리 작성하지 않은 외부 모듈/학문 분야로 natural language→실제 작동 모듈→직접 편집→후속 변경→AI 없이 재현. cold/warm/reuse와 preview/creative-ready 분리. 일반 호환 라이브러리 5–10분, 복잡 초기 통합 60분 이내, 재사용 10초 이내, 단순 변경 1분 이내는 목표이며 실측 전 보장 아님. 모델 능력과 공통 runtime/템플릿 효과를 대조군으로 분리, 시간·토큰/비용·성공률·p50/p90/p95·정확성/안전·원본 보호·실시간 성능·권리·rollback. 실패/중단/미측정 포함. holdout 고정 및 독립 평가, 데이터 가족 누출 방지. 테스트를 쉽게 바꿔 통과하거나 미검증 결과를 완료로 표시 금지. 과학적 타당성과 미학은 별도 검토.

## V2-NATIVE-01 · 역할과 독자 실행
RENAT AI는 개방형 진화의 탐색·변이·후보 설계와 역설계를 포함해 연구·합성·학습을 담당한다. Table의 공통 런타임은 분기·관측·결정론적 실행·검증·가역 편집을 맡는다. 기초 포트 연산을 조합하거나, 유체·광선 추적·리토폴로지처럼 전문 알고리즘이 필요하면 검증된 라이브러리를 선택해 같은 계약으로 통합한다. 주요 경로는 Blender·TouchDesigner·Max·Pd·Ableton 설치나 원격 앱 상태에 의존하지 않는다. 두 개발 트랙은 독립적으로 진척하되 초기부터 같은 계약 버전·호환 시험 자료를 공유한다. AI는 파라미터·패널 명세를 제안하고 Table의 내부 카탈로그와 명령 검증을 이용한다. A2UI·Diffusion UI·Gestalt는 검증 조건부다. [UCE 설계](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md) · [UI 조건](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/GENERATIVE_UI.md).

## ACS-01 탐색과 합성의 연결
[AI 상세](ADAPTIVE_CREATIVE_INTELLIGENCE.md). 기존 능력·조작 축·제약의 탐색으로 해결 가능한지 먼저 판단하고 공간 확장에 필요한 때만 LCE A/B/C/D 경로를 사용. 새 모듈은 실제 출력과 조작 근거를 가진 후보로 제안하고 사용자 선택·직접 수정·고정·AI 없는 replay를 검증. 별도 loop/harness 없이 기존 Genesis 4계층을 재사용.
