# RENAT AI — Genesis (전면 개편 2026-12-04)

**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.


RENAT AI는 자체 가중치와 궁극적인 독자 기반 신경망을 갖는 범매체 창작 지능이다. 이전 개발 계획은 중단하고 신규 구현으로 시작한다. 이전 코드·연구·실패·작품은 별도 브랜치와 Git 이력에 보존하되 신규 구현의 필수 의존성이 아니다.

**현행 원본:** [GENESIS.md](GENESIS.md) — [ARCHITECTURE](ARCHITECTURE.md) · [ROADMAP](ROADMAP.md) · [LEARNING](LEARNING.md) · [EVALUATION](EVALUATION.md) · [HARDWARE](HARDWARE.md) · [CREATIVITY](CREATIVITY.md) · [VISION](VISION.md) · [RESEARCH_INDEX](RESEARCH_INDEX.md) · [AGENTS](AGENTS.md).
[기술 선별 및 실험](research/development-plan/TECHNOLOGY_PORTFOLIO.md) · [전환 실행 계약](research/development-plan/MIGRATION.md).

이전 main 계획은 커밋 06e03d8166194fd8e553b6fab619b33cc06edccb에 보존. 실제 구현 후보는 renat-0.1-cwi@d1b7b3e67784e07db49822edd1d40238589e3fcb 및 renat-0.1@270d5e8b945b813672a54fab88e53b93196fb9be. 병합/실행 검증은 아직 아님. 로컬 Obsidian은 AgentOS/Projects/RENAT-AI의 Git 작업 사본을 그대로 사용; 자동 동기화는 가정하지 않는다. 기존 wiki/server.mjs와 scripts/knowledge-pack.mjs 유지. 비공개 자산·대형 가중치는 Git 밖에 보존한다.

**Genesis G0 구현(브랜치 `genesis/g0`):** [G0 보고](research/genesis/G0.md) · [기술 조사](research/genesis/technology-scan-2026-12.md). 실행: `python3 -m unittest discover -s tests` · `python3 -m genesis g0`.

**Genesis G1-prep(브랜치 `genesis/g1-prep`):** [보고](research/genesis/G1-prep.md) · [G1 런북](research/genesis/G1-runbook.md). `python3 -m genesis bench --planner reference` · `python3 -m genesis probe-sandbox`.

**Genesis G2-lowend(브랜치 `genesis/g2-lowend`):** [보고](research/genesis/G2-lowend.md) · [PC 런북](research/genesis/PC-runbook.md) · [UCR 계약](research/genesis/UCR-contract.md). 바로 쓰기: `python3 -m genesis studio --open`.

## 2026-12-05 — RENAT AI × Renat Table V2
[RENAT AI 확장 능력](CAPABILITY_SYNTHESIS.md) · [공동 LCE 계약](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md). [V2의 독자 실행과 책임 구분](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md)에 따라 RENAT AI가 개방형 진화·역설계와 능력 합성을 담당하고 Table이 실행·편집한다. 기존 Genesis 네 계층과 G0~G6에 편입. 문서 반영은 구현/학습 완료 아님. Obsidian은 기존 Git 작업 사본을 동기화하며 별도 복제본/동기화 서비스 추가 금지.
