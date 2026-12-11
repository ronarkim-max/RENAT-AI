# 관측 경량화: Table 작품 digest와 delta (2026-12-12)

**흡수한 근거 (재실험하지 않음):**
- Sculta의 delta-first `observe()`: 관측 토큰 중앙값 609 → 166(제작자 보고).
- Cochlea의 짧은 digest.
- Beyond Plain MCP의 타입 있는 반환 형태.

**구현 (`genesis/table_digest.py`, Table 코드 변경 없음):**
- 입력은 Table 자신의 `/api/work` view다.
- digest에 남기는 것: 노드 종류, 기본값과 다른 매개변수만, 보호와 도메인, 배선, 문제 요약, revision 해시.
- 빼는 것: 표면 전체, 팔레트, 배치, 기록. 이들은 핸들로 다시 조회한다.
- delta는 두 view 사이에서 바뀐 것만 담는다. 커밋은 여전히 Table의 expectedRevision/expectedHash가 검사한다.

**실측** (Table main f38993c의 Session으로 작품 2(확장 법칙, 노드 41개)를 실제로 만들고, Qwen3.5 토크나이저로 셈):

| 관측 | 토큰 |
|---|---|
| `/api/work` 전체 | 45,699 |
| content만 | 11,193 |
| **digest** | **902** (전체의 1/51, content의 1/12) |
| 편집 1회 후 전체 다시 읽기 | 45,989 |
| **편집 1회 후 delta** (`setParam` 2개) | **35** (1/1,300) |

- 편집 명령은 실제 Session.commit으로 적용했다(origin `ai:renat`, revision 1 → 2).
- 이것은 4B 모델의 16K 문맥에 작품 전체 관측이 **들어가지 못하던 것**(45.7K)을 들어가게 만든다. 따라서 품질 비교 이전에 가능성 조건이다.
- 한계: digest만으로 계획한 편집의 성공률은 아직 재지 않았다. 다음 단계는 같은 작품 편집 과제를 content 대 digest로 주고 유효 커밋률, 토큰, 시간을 비교하는 것이다.
- 사실 하나: 확장 법칙 모듈에는 `speed` 매개변수가 없어서 Table이 `unknown-param`으로 거절했다. 계약이 의도대로 작동했다.
