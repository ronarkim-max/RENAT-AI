# UCR 0.2 · RENAT AI ↔ Renat Table 공통 작품 계약

상태: **구현·시험 완료(이 저장소 기준), Table 쪽 채택은 미결.** 코드 [renat/ucr.py](../../renat/ucr.py) · 실행기 [renat/runtime.py](../../renat/runtime.py) · 시험 [tests/test_ucr.py](../../tests/test_ucr.py). 상위 근거: [Creative World Intelligence](../development-plan/CREATIVE_WORLD_INTELLIGENCE.md), Table V2 [PR #3 UCE](https://github.com/ronarkim-max/Renat-table-v2/pull/3)(미병합, 설계 문서뿐이며 코드 없음).

## 결정: 그래프 핵심은 Table V1의 것을 그대로 쓴다

Table V2에는 아직 코드가 없다. 실제로 작동하는 Creative State/Typed IR은 Table V1(`creative-workstation`)의 `Project`(schemaVersion 3)다. 그 `composition`을 UCR의 그래프 핵심으로 쓴다(nodes/nodeOrder/edges/edgeOrder, 포트의 domain·unit·shape, 매개변수 base/min/max/unit, 명시적 delay, state 슬롯, effects, tags). RENAT는 Table에 없는 것만 `renat` 아래에 더한다. 두 번째 그래프 형식은 만들지 않았다.

| 영역 | 위치 | 내용 |
| --- | --- | --- |
| 그래프 | `composition` (= Table V1) | 노드 종류 8가지(source·mapper·audio·visual·output·delay·external·mapping), 포트 id는 노드 안에서 유일, 다중 입력은 combine 정책 필수, 0-지연 순환 금지 |
| 시계 | `renat.clock` | ticks/s 48000, 오디오 48 kHz, 프레임 30 fps, 물리 240 Hz, 길이(ticks) |
| 세계 | `renat.world` | 좌표계, 단위계(SI), `law_mode: physical | artistic`, 물체(강체·링크·관절), 근사 가정 목록 |
| 의도 | `renat.intent` | 원문, must / must_not / options, **보호 구간** |
| 모듈 | `renat.modules[node]` | op, source_ref, `editability: native | source | opaque`, provenance, 시험 보고 |
| 권리·이력 | `renat.rights`, `renat.history` | 권리 상태·허용 목적, 리비전마다 작성자(renat/artist/table)·diff·승인 여부 |

## 교환 규칙 (to_table_project / from_table_project)

- RENAT 전용 연산 노드는 `mock: true` + 태그 `renat.op:<id>`로 내보낸다. Table은 보여 주고 편집하고 보존하지만 실행하는 척하지 않는다.
- Table V1에 없는 단위(m/s, rad/s, N·m, kg·m² 등)는 내보낼 때 빼고 목록으로 보고한다. 돌아올 때 같은 포트·매개변수에 복원한다. 몰래 변환하지 않는다.
- Table에서 새로 생긴 노드는 `editability: native` 모듈로 들어온다. RENAT 실행기가 모르는 op은 **실행하지 않고 보존**한다(`unsupported` 목록).
- 돌아온 문서는 새 리비전이 되고, 구조 diff(노드·간선 추가/삭제, **간선 재연결**, 포트 변화, 매개변수 변화)를 이력에 남긴다.
- 승인되지 않은 편집은 이력에만 기록하고 적용하지 않는다. 보호 구간 안의 신호를 바꾸는 리비전은 `protected_ok` 게이트가 거부한다(두 리비전을 실제로 실행해 비교).

## 검증 증거 (2026-12-04)

| 시험 | 결과 |
| --- | --- |
| `tests/test_ucr.py` (모델 없음) | 13/13 통과: 중복 포트 id·0-지연 순환·단위 불일치 거부, 지연을 통한 되먹임 실행, 미승인 제안 미적용, 보호 구간 안/밖 편집 판정, 무편집 왕복 구조 동일, **Table V1 `parseProject`가 내보낸 문서를 수용** |
| Table V1 검증기 | `main`(3c590aef)과 최신 작업 가지 `claude/ui-r5`(dad79a4a) 둘 다 UCE-002·UCE-004 문서를 수용, `analyzeExecution` executable |
| Table V1 구조 원리 지도(`mapOfProject`) | RENAT가 만든 바람 기계를 Table 분석기가 읽어 "lamp ← 입력 wind, 상태 rotor, 고리 없음, 독립 실행 가능"으로 판정. RENAT는 역할·인과 경로 분석을 따로 만들지 않고 이것을 재사용한다 |
| 첫 시도에서 Table이 거부한 것 | 같은 노드 안 입력·출력 포트 id 중복(gear·lamp·alloc). UCR 검증에 같은 규칙을 넣고 포트 이름을 고쳤다 |

## Table 쪽에 제안할 것 (Table 저장소는 이 작업에서 바꾸지 않았다)

1. `model/units.ts`에 물리 차원 추가: speed(m/s), angular-speed(rad/s), force(N), torque(N·m), mass(kg), inertia(kg·m²), power(W), energy(J). 그러면 단위를 빼지 않고 왕복할 수 있다.
2. `renat.op:*` 태그 노드를 "외부 지능 모듈"로 표시하는 UI 배지. 실행은 RENAT 런타임이나 이후 공통 런타임이 맡는다.
3. 소리·영상 생성 노드(audio/visual)를 Result(`output`)로 잇는 규칙 정리. 지금 내보낸 문서에서 Table은 sound·picture를 '출력까지 경로 없음(정보)'으로 표시한다.
4. 보호 구간(`protected_ranges`)과 리비전 승인 상태를 Table의 Undo/분기/Shadow Runtime 기록과 같은 이력으로 합치는 방법.

## 아직 아닌 것

- Table 앱 화면에서 사람이 실제로 편집한 왕복은 아니다. UCE-004의 편집은 Table V1 JSON을 Table이 저장하는 형식 그대로 고쳐서 만들었다.
- 공통 런타임은 아직 하나가 아니다. RENAT 참조 실행기(Python, 오프라인)와 Table V1의 실시간 엔진(TypeScript/오디오 워크릿)이 같은 계약을 따로 실행한다. 같은 작품을 두 실행기에서 돌려 프레임 단위로 비교하는 시험이 다음이다.
- 2D 그림(UCE-001), 전시 공간(UCE-003), 새 연산 등록(UCE-005)은 아직 하지 않았다.
