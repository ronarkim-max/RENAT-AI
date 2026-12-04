# 단일 코어와 Table/독립 실행 통합 (G0/G2)

현행 상위 계약: [Genesis](../../GENESIS.md) · [로드맵](../../ROADMAP.md) · [기술 포트폴리오](TECHNOLOGY_PORTFOLIO.md) · [전환](MIGRATION.md). 이전 명세는 Git 커밋 06e03d8166194fd8e553b6fab619b33cc06edccb에서 보존한다. 아래 내용은 신규 실행 계약이며 실험 완료 보고가 아니다.

기존 renat-0.1-cwi의 core.py/model.py/ucr.py/runtime.py/render.py/API/CLI/MCP/UI를 인벤토리하고 재현 후 재사용. 새로운 프레임워크 전체를 복제하지 않는다. 기존 연구 wiki와 지식 스크립트는 유지.
ModelBackend: capabilities/load/infer/cancel/unload/health와 manifest·resource limits. Creative runtime은 모델과 분리하되 공통 work/revision/IR 계약 사용. UI·MCP·API·CLI는 같은 core를 호출한다. Table V2의 현행 Creative IR 및 편집 계약을 확인해 어댑터를 작성; V1 호환을 V2 완료로 취급하지 않는다.
정상/오류/중단/복구/버전 전환/원본 보존 및 protected-range 검증. 고정 시드와 별도 프로세스 리플레이. 오디오 callback에서 모델 추론·학습·파일 I/O 금지. 실제 하드웨어 권한, 네트워크, 파일, 비용을 명시적 계약으로 제한. 모델 변경 시 사용자 프로젝트와 기억을 보존한다.
Compute: 모델별 한 개 추론 기본 엔진, 한 개 학습 기본 경로. 대체 엔진은 실험으로 격리하고 검증 후 선택. 로컬/개발/임대 프로파일을 동일 계약에 연결. Obsidian은 기존 Git 작업 사본을 사용, 충돌 없는 동기화 확인.
