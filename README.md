# RENAT AI

> **2026-12-04 현행 개정:** 차세대 주력은 Nemotron 74B. Qwen 0.1 및 실제 렌더는 renat-0.1 브랜치에 보고됐으며 Nemotron 실험은 미실행. [통합 전환 명세](research/development-plan/FOUNDATION_TRANSITION_2026-12-04.md).


우리 가중치로 동작하는 다매체 창작 지능을 연구한다. 현재는 연구 저장소와 로컬 지식 코어의 초기 검증 단계다. 자체 모델 학습·공개·실제 작품 생성은 아직 하지 않았다.

- 방향: [VISION](VISION.md), [ROADMAP](ROADMAP.md), [ARCHITECTURE](ARCHITECTURE.md)
- 연구: [CREATIVITY](CREATIVITY.md), [LEARNING](LEARNING.md), [EVALUATION](EVALUATION.md), [HARDWARE](HARDWARE.md)
- 이어서 하기: [RESEARCH_INDEX](RESEARCH_INDEX.md), [작업 원칙](AGENTS.md)
- 검증: 저장소 루트에서 `node scripts/knowledge-pack.mjs --verify` 또는 `node scripts/knowledge-pack.mjs` (로컬 읽기 및 출력만).

## 로컬 연구 위키

Windows에서 **Open Research Wiki.cmd**를 열면 Markdown과 JSON을 읽는 HTML 위키가 기본 브라우저에서 열립니다. 터미널에서는 `node wiki/server.mjs`로 실행합니다.

## GitHub ↔ Obsidian

기존 Second-Brain 볼트 안의 `AgentOS/Projects/RENAT-AI`가 이 저장소의 Git 작업 사본이다. Obsidian에서 이 폴더의 Markdown을 열면 별도 복제본이 아니라 Git이 보는 바로 그 파일을 편집한다. 다른 기기에서는 같은 비공개 저장소를 원하는 볼트 하위에 클론한다. 새 문서의 내부 연결은 두 환경에서 모두 작동하는 상대 Markdown 링크를 쓴다.

작업 전에 `git status`, 필요할 때 `git pull --ff-only`, 작업 후 차이와 출처를 확인해 커밋·푸시. 충돌이 나면 기존 파일을 덮어쓰지 말고 비교한다. Obsidian 편집만으로 원격이 갱신되지는 않는다. 자동 동기화, 회사 운영·에이전트 조직은 설치하지 않았다. 기존 RI 노트는 원래 위치에 보존한 역사 자료이며, 이후 RENAT AI의 현행 지침은 이 저장소에서 관리한다.

가중치, 원음, 미공개 작품 원본, 대용량 데이터 및 비밀은 커밋하지 않는다.

## 2026-12-04 새 연구 방향
[Creative World Intelligence](research/development-plan/CREATIVE_WORLD_INTELLIGENCE.md)와 [1~7단계 연구개발 계획](research/development-plan/README.md)을 현행 방향으로 참조한다. Table V2의 Universal Creative Environment와 공통 작품·실행·편집 계약을 공유하며 물리/공간/인과 추론, 역설계와 편집 가능한 창작 도구 발명을 강화한다. 기존 연구 및 첫 가중치 검증은 유지한다. Table의 관련 개정은 [PR #3](https://github.com/ronarkim-max/Renat-table-v2/pull/3)에 있으며 아직 미병합이다.
