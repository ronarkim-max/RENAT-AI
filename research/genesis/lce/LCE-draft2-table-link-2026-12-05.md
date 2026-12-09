# LCE-01 `01-draft.2` 동기화와 Table 연동 첫 종단 실행 — 2026-12-05

브랜치 `claude/lce-01-draft2` (genesis/lce-01 @765988b 위). 대응 Table 브랜치: `Renat-table-v2` `claude/v2-core-vertical-01`.

## 바뀐 것
- `contracts/lce-01`을 Table 정본과 동기화(`UPSTREAM.json` 해시 고정, 기존 시험이 일치 확인). `01-draft.2` 변경점: JCS 정규화(언어 무관 module.hash), `modhost.py --serve` 영속 세션, `lce_conformance.py plan/score`. RENAT AI 내부 기록용 `genesis.util.canonical`은 LCE 계약이 아니므로 바꾸지 않았다.
- `genesis/table_link.py` + `python -m genesis table inspect|propose`: 실행 중인 Table을 읽고 능력 제안(봉인된 모듈 + fixture + 제안 연결/패널)을 제출한다. RENAT AI는 에이전트 토큰만 가지며 Table이 강제한다: origin은 `ai:`/`tool:`만, 제안 적용·거절·보호 변경·사람 사칭 불가(403). 적용은 실행 링크로 열린 사람 세션만 가능. Table의 편집기·스케줄러·UI를 복제하지 않는다.
- 로컬 `codex/genesis-lce-native-slice`(c140b1b)의 `propose.cjs`는 Table의 `lce-preview/0.1`을 대상으로 했고 그 형식이 Table 코어로 대체되어 이 브랜치에 옮기지 않았다. 파라미터 제안은 이제 `Table.command([...setParam], origin="ai:renat-genesis")`로 같은 명령 경로를 쓴다(보호·범위·revision 검사는 Table이 한다).

## 종단 실행 (`e2e-2026-12-05/run_e2e.py`, 증거 `evidence-linux.json`)
사람 아이디어(반딧불이 동기화) → 기존 능력 탐색 0건 → 경로 B(직접 합성) → Kuramoto 모듈 제안 → Table 격리 검증 4/4 → 사람 승인 적용 → 사람 편집(결합 0/4에서 질서 변수 0.13/0.99) → 보호 파라미터 AI 수정 거부, 에이전트의 사람 사칭·적용 403 → 후속 요청 v0.2(켜진 비율 출력·기준 파라미터)로 교체, 파라미터·보호·연결 유지 → AI 없이 재열기, 같은 head·같은 출력 → Undo로 v0.1 복귀. `tests/test_table_link.py`가 Table 체크아웃이 있으면 이 실행을 회귀 시험으로 돌린다.

## 능력의 출처 (구분 필수)
두 모듈 소스는 **개발용 외부 모델**(이 세션의 Claude)이 썼다. origin `ai:dev-external(claude-opus-5-5)`. RENAT AI 독자 모델의 합성 능력 증거가 아니다. 이번에 검증된 것은 RENAT AI 측 제출 경로와 Table의 검증·적용·편집·복원이다.

## 다음
1. 합성 루프 최소판: 의도 → Table registry/경험 검색 → (A 재조합: 기존 primitive 그래프 제안 / B 코드) → 모듈+fixture 생성 → `table_link.propose`. 로컬 모델(PC Qwen/Bolt)과 교사 모델 사용을 실행별로 기록.
2. 이 E2E의 제안·검증·편집 기록을 경험 레지스트리에 넣어 재사용 후보로 추상화(L5).
3. holdout 미지 분야 패키지로 LCE-001 시간 측정(cold/warm/reuse).

## 보안 수정 반영 (같은 날)
Table 독립 검토에서 제안 검증 단계의 파일시스템 접근 등 결함이 발견되어 수정되었다(Table `docs/IMPLEMENTATION_STATUS.md`). 공유 계약 쪽 변경: `modhost.py`가 소스 바이트에서만 로드(.pyc 무시)하고 serve 모드에서 모듈 stdout을 분리, 참조 실행기 `-B`, JCS lone surrogate 거부. E2E 스크립트의 사람 동작은 실행 링크로 얻은 사람 세션(`Human`)으로 수행하며 이 클래스는 RENAT AI 라이브러리에 두지 않았다.

## 인수인계 상태 (2026-12-09)
- 이 브랜치(8782362까지)는 Table `claude/v2-core-vertical-01` f730760 시점의 계약 사본을 고정한다. Table 쪽 계약은 이후 `claude/v2-runtime-02`에서 RFC 8785 공식 벡터·엄격 파싱(중복 키·lone surrogate 거부)·Apache-2.0(`contracts/lce-01`만)이 추가됐다. 이 사본은 아직 그 상태로 갱신되지 않았다.
- `genesis/lce-01`(c3c91c2, 실측 원본 보존 7ecfbeb)은 `01-draft.1`에 실패 메시지 관측값을 추가하고 LCE-001 holdout 부분 실측을 기록했다. draft.2와 미합류 — 다음 작업 1순위(두 저장소 같은 계약 해시·같은 fixture digest).
- Windows에서 AI 생성 코드를 격리 실행하는 경로는 Table에 WSL2 sandbox로 구현·실기 검증됨(16/16 차단). RENAT AI는 별도 격리를 만들지 말고 이 경로를 재사용하는 것을 검토한다.
- 현재 상태·다음 작업: Table `claude/v2-handoff-2026-12-09`의 `HANDOFF.md`.
