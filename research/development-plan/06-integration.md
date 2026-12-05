# 단일 코어와 Table/독립 실행 통합 (G0/G2)

**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.


현행 상위 계약: [Genesis](../../GENESIS.md) · [로드맵](../../ROADMAP.md) · [기술 포트폴리오](TECHNOLOGY_PORTFOLIO.md) · [전환](MIGRATION.md). 이전 명세는 Git 커밋 06e03d8166194fd8e553b6fab619b33cc06edccb에서 보존한다. 아래 내용은 신규 실행 계약이며 실험 완료 보고가 아니다.

Genesis 요구사항에서 단일 코어 및 접점을 신규 설계한다. 과거 구현은 실험 참조로만 조사하고 무조건 이식하지 않는다. 검증된 외부 라이브러리와 공통 계약은 재사용한다. 기존 연구 wiki와 지식 스크립트는 유지.
ModelBackend: capabilities/load/infer/cancel/unload/health와 manifest·resource limits. Creative runtime은 모델과 분리하되 공통 work/revision/IR 계약 사용. UI·MCP·API·CLI는 같은 core를 호출한다. Table V2의 현행 Creative IR 및 편집 계약을 확인해 어댑터를 작성; V1 호환을 V2 완료로 취급하지 않는다.
정상/오류/중단/복구/버전 전환/원본 보존 및 protected-range 검증. 고정 시드와 별도 프로세스 리플레이. 오디오 callback에서 모델 추론·학습·파일 I/O 금지. 실제 하드웨어 권한, 네트워크, 파일, 비용을 명시적 계약으로 제한. 모델 변경 시 사용자 프로젝트와 기억을 보존한다.
Compute: 모델별 한 개 추론 기본 엔진, 한 개 학습 기본 경로. 대체 엔진은 실험으로 격리하고 검증 후 선택. 로컬/개발/임대 프로파일을 동일 계약에 연결. Obsidian은 기존 Git 작업 사본을 사용, 충돌 없는 동기화 확인.

## 2026-12-05 공동 실행 계약
[Capability Synthesis](../../CAPABILITY_SYNTHESIS.md)가 참조하는 Table V2 LCE-01을 공통 정본으로 사용한다. 기존 UCR/IR/ABI를 확장하고 모듈별 source/lock/port/parameter/lifecycle/tests/provenance를 고정. Table은 작품 상태 정본, standalone은 동일 규격·fixture. 자동 UI 및 증분 적용, isolated worker, 안전 경계 교체, 직접 편집/rollback 검증. 중복 런타임/하네스 금지.

두 제품의 별도 개발 트랙은 공통 버전과 시험 자료로 초기부터 통합한다. 독자 실행과 적응형 UI의 공통 기준은 [Capability Synthesis](../../CAPABILITY_SYNTHESIS.md)를 따른다.
