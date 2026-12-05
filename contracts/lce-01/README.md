# LCE-01 공동 모듈 계약 — RENAT AI 측 초안 `01-draft.1`

정본은 [Renat-table-v2 docs/LIVE_CREATIVE_EXTENSIBILITY.md @4bba523](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md). 이 디렉터리는 그 §4를 실행 가능한 스키마와 시험 자료로 옮긴 **제안**이다. 버전은 Table 측 실행으로 같은 fixture가 통과한 뒤 함께 고정한다.

- `module.schema.json` — manifest JSON Schema.
- `fixtures/<name>/` — `module.json`(봉인됨), `module.py`, `fixture.json`(cases, 기대값, atol).
- 참조 호스트: `genesis/modhost.py` (stdlib+numpy, `python -I modhost.py session.json result.json`).

## Table에서 같은 시험을 돌리는 법
1. `module.json`을 스키마로 검증하고 `module.hash == sha256(canonical(manifest − module.hash − evidence))`, 각 source 파일 sha256을 확인한다. canonical = `json.dumps(sort_keys=True, ensure_ascii=False, separators=(",",":"))`.
2. `fixture.json`의 case마다 ops(없으면 `init(params, seed)` → `step(inputs, n, rate_hz)`)를 Table 런타임에서 실행한다.
3. 출력에 `expect`의 property check를 적용하고, 포트별 digest(1e-9 양자화 SHA-256)를 보고서에 남긴다.
4. RENAT AI 측 보고서: `python -m genesis lce-check --out report.json` → 두 보고서의 통과 여부와 digest를 대조한다.

## 합의 대기 항목
ID 대소문자, `static` time_domain, geometry.mesh 배열 형식, `restore.from_op`, digest 규칙, 무격리 플랫폼 정책. 상세: [research/genesis/lce/LCE-gap-2026-12-05.md](../../research/genesis/lce/LCE-gap-2026-12-05.md).

fixture 코드는 RENAT AI 저장소의 first-party 자료다. 공개 Table 저장소로 옮길 때는 사용자 승인을 받는다(비공개 연구 자료는 포함하지 않음).
