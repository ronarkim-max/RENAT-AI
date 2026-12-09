# AI 브랜치 통합과 01-draft.2 계약 정렬 — 2026-12-09

브랜치 `genesis/integration-01` = `genesis/lce-01`(7ecfbeb) + `claude/lce-01-draft2`(2fdf2f8) 병합. `contracts/lce-01`은 Table `claude/v2-handoff-2026-12-09`(d38264b, `claude/v2-runtime-02` 6b8719e와 동일 내용)의 **바이트 동일 사본**이다(UPSTREAM.json 33파일 해시). `.gitattributes`에 `contracts/lce-01/** -text`를 추가해 RFC 8785 벡터 LICENSE의 CRLF 정규화로 해시가 어긋나는 것을 막았다.

## 실측 (Linux 컨테이너)
| 시험 | 결과 |
|---|---|
| RENAT AI 전체 단위 시험 | 74 + synth 관측 피드백 1 = 통과 |
| `python -m genesis lce-check` (01-draft.2, Genesis 샌드박스) | 4/4 fixture 통과 |
| `contracts/lce-01/tools/test_jcs.py` | 통과 |
| Table `node src/host/conformance-cli.ts` (d38264b) | Table 런타임 전 fixture 통과, 참조 호스트 대비 digest 일치 (`table-conformance-d38264b-linux.json`) |
| Genesis 샌드박스 vs 참조 호스트 digest | 비교 가능 4 case 모두 일치. `network_denied`는 참조가 무격리라 설계상 실패해 비교 대상 아님 (`digest-comparison.json`) |
| **RENAT AI ↔ Table 종단 시험** `tests/test_table_link.py` (`RENAT_TABLE_DIR`=d38264b 체크아웃, `npm ci && npm run build:ui` 후) | 통과: 제안 → Table 격리 검증 → 사람 적용 → 편집 → 보호 거부 → v0.2 교체 → AI 없이 재열기 동일 → Undo |

**한계:** 모두 Linux 컨테이너 실행이다. 사용자 PC(Windows/WSL2)에서의 양쪽 실행은 미검증. E2E의 모듈 소스는 개발용 외부 모델이 작성했다(RENAT 합성 아님). 계약은 아직 draft이며 영구 버전 확정 아님.

## 판단
- draft.1의 실패 메시지 관측값 개선(`_summary`)은 공유 계약에 다시 넣지 않았다. 사용처가 RENAT AI 합성 하네스뿐이므로 `genesis/synth.py`가 실패 case를 재실행해 관측값을 붙인다(**synth-v3.1**, 피드백 내용은 v3와 같음). 공유 계약을 덜 바꾼다.
- Table PR #5(01-draft.1)는 이 통합으로 대체되었다. 닫는 것은 소유자 판단.
