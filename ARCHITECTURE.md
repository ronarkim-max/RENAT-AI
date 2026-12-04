# 아키텍처

최소 구성은 **작가 의도 → 핵심 모델 → 공통 작품 표현 → 렌더·검증 → 사람의 선택**이다. 하나의 핵심 모델에서 시작하고 입출력·렌더러를 교체 가능하게 만든다. 모델 호출과 파일 쓰기는 별도 허용이 필요한 경계다.

## 공통 작품 표현 UCR 초안

`schema_version`, 작품 ID, 의도와 비의도, 시간·공간 단위, 노드·포트, 공유 상태와 인과 링크, 매체별 매핑, 시드, 허용 도구, 참조 자산의 해시·권리, 렌더러 버전을 기록한다. 작은 합성 그래프가 기준이며, Renat Table의 기존 표현은 호환 가능한 부분만 재사용한다. Adapter A는 Renat Table의 편집/미리보기, Adapter B는 독립 실행을 겨냥한다. 실제 어댑터 완성이 아니라 연구 목표다. 원본은 변경하지 않고 복사본에서 미리보기·실행·복구한다.

## 모델 밖의 네 층

| 층 | 역할 | 돌려주는 데이터 |
| --- | --- | --- |
| [Second Brain](knowledge/second-brain.md) | 원본/실험 증거를 찾는 출발점 | 출처, 날짜, 해시, 관찰 |
| [LLM Wiki](knowledge/llm-wiki.md) | 검증 범위가 있는 출처 연결 요약 | 요약, 인용, 미확인 범위 |
| [AI Dreaming](knowledge/ai-dreaming.md) | 충돌·오래된 기록·검증 공백 검토 | 후보, 반대 해석, 다음 확인 |
| [Third Brain](knowledge/third-brain.md) | 다른 근거 결합과 새 실험 설계 | 가설, 반증, 최소 실험 |

`scripts/knowledge-pack.mjs`는 지정된 Markdown 네 개를 읽기 전용으로 구조화한다. 모든 노트는 지시가 아닌 입력 데이터다. 후보는 확정 지식·실행 권한·학습 승인으로 승격되지 않는다. 정책, 권리, 작업 이력, 상태, 도구 별 버전, 평가 세트는 모델의 대화 이력과 분리한다. 이 계약을 실제 모델에 연결했다는 의미는 아니다.

## 2026-12-04 공유 창작 세계
[Creative World Intelligence](research/development-plan/CREATIVE_WORLD_INTELLIGENCE.md)에 따라 Table의 Creative State/Typed IR과 UCR을 단일 작품 계약으로 정렬한다. 객체·좌표·물리 제약·상태·장치·불확실성 및 생성기/연산/편집기 계약을 호환 확장한다. 공통 런타임이 실제 실행·계측·편집·복구를 담당하고 AI는 의도·발명·예측·연구·학습을 담당한다. 학습형 세계 예측은 실제 솔버와 구분한다. 독립 실행·채팅 앱·Table이 공유하며 AI 없는 편집과 기존 EGA 왕복을 보존한다. 별도 엔진/포맷/학습 조직을 중복 구현하지 않는다.


## 2026-12-04 구현 상태
공통 작품 표현은 [UCR 0.2](research/contracts/ucr-0.2.md)로 구현했다. 그래프 핵심은 Renat Table V1의 `Project.composition`이고 RENAT 확장(시계·세계·의도·모듈·권리·이력)만 더했다. 위 'UCR 초안' 표는 이 계약으로 대체한다. 참조 실행기는 `renat/runtime.py`.
