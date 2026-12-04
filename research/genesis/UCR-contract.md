# UCR 0.1 — RENAT AI ↔ Renat Table V2 공통 작품·실행·편집 계약 (제안)

근거: Renat-table-v2 PR #3 `docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md`(§2 공통 세계·계약, §7 책임 경계, §9 UCE-002/004), `docs/RENAT_AI_SUBSTRATE.md`(Capability ABI, Harness, Eval/Trace). Table 저장소는 수정하지 않았다. 아래는 Table 측 합의를 위한 제안이며, 구현·검증은 RENAT 측(`genesis/ucr.py`, `contracts/ucr-0.1/`)에서만 했다.

## 1. 원칙
- **하나의 표현**(UCE §2 "두 포맷/두 실행기 금지"): UCR은 Genesis Creative IR의 교환 뷰다. `_ir`에 정본을 싣고, 타입이 붙은 뷰(objects/laws/connections)는 Table이 읽고 편집하는 면이다. 왕복 해시 동일을 테스트로 보장한다.
- **모르는 것은 보존**(UCE-004 "지원 불가 구조 보존"): Table 전용 필드와 RENAT가 모르는 객체는 `extensions`로 돌려준다.
- **AI 없이도 실행·편집**: UCR은 AI 호출 없이 실행 가능한 그래프다. AI는 제안자이고, 실행기와 편집 트랜잭션이 권위를 갖는다(UCE §7).

## 2. 문서 구성
| 블록 | 내용 | UCE 대응 |
|---|---|---|
| `work` | 안정 ID, 현재 revision, 계보(rev/hash/parent/author) | 안정 ID·계보 |
| `version_lock` | IR 스키마, 실행기 버전 | version lock |
| `world` | seed, 길이, 단위, 시간축(audio/frame/control 비율), 좌표계(오른손, +z up, m) | 단위·시간기준·좌표 |
| `objects` | role(source/law/medium), 파라미터, **타입 포트**(type·unit·range·time_base), editability | 타입 포트·단위·범위·속도 |
| `laws` | kind, **mode(physical/artistic)**, source_domain, params | 물리 모드 검증 vs 예술 모드 법칙 변형 |
| `connections` | from/to 포트, latency_s | 지연 명시 피드백 |
| `constraints` | physical 모드 검사 목록 | 허용 범위 검증 |
| `protected`, `permissions`, `rights` | 보호 구간, 장치·네트워크 권한(모델 변경 불가), 자산 권리·해시 | 원본 보호·권리 |
| `modules` | source_ref + source sha256, I/O, parameter/state schema, deps, seed, resource bounds, editability, provenance, test report | 모듈 계약 |
| `extensions` | Table 전용·미지원 구조 | 보존 |

## 3. 편집 트랜잭션 (`edit.schema.json`)
`{txn_id, base_revision, author, ops[], intent_note}`
- `base_revision`이 현재 head가 아니면 거부(stale). 다시 동기화해야 한다.
- author 규약: 사람의 직접 편집 `human:<id>`, Table 자동화 `table:<id>`, 모델 `model:<id>`, 에이전트 `agent:<id>`. **사람만 보호 구간·권한을 바꿀 수 있다.**
- 결과: 새 revision, forward/backward diff(경로 목록), undo 지시.

## 4. 실행 기록 (`execution.schema.json`)
- `observed`: 실행기가 측정한 값과 산출물 해시
- `predicted`: 모델의 주장(검증 안 됨)
- `estimated`: 근사

Substrate 문서의 "실제 관측 vs 예측 vs 추정" 구분을 필드 수준에서 강제한다.

## 5. Capability 기술자 (`capability.schema.json`)
`compile_plan, execute, render_preview, perturb_rule, compare_observations, apply_edit, analyze` — 입력·출력·부작용·권한·시간영역·검증·롤백. Substrate 초안의 `simulate_branch / perturb_rule / compare_observations / render_preview / rollback`과 이름을 맞췄다. UI·MCP·CLI가 같은 트랜잭션 경로를 쓴다는 원칙을 따른다.

## 6. Table 측 결정이 필요한 항목
1. Table Creative State/Typed IR의 실제 필드와 UCR 블록의 대응표(Table V1 코드 감사 후).
2. 시간축: Table의 멀티레이트 실행기 비율을 `world.time_bases`로 표현할지 여부.
3. 3D·물리 엔진(Rapier, OpenUSD 메타데이터)의 객체를 `objects.role`에 추가할 값(예: `body`, `joint`, `field`).
4. author 네임스페이스와 서명(사람 편집에도 서명을 요구할지).
5. UCE-002 바람-회전체-관절: RENAT의 `wind_rotor` 모듈은 1차 회전체 근사다. 관절·링크는 Table 물리 엔진의 모듈로 연결해야 한다.
