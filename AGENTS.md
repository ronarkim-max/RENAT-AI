# 개발 에이전트 지침 — Genesis

## FC-02 실행 지침 (2026-12-08)
FC-01 관련 실험은 [실행 프로토콜](research/development-plan/FRONTIER_EXECUTION.md)을 확인하고 기준선·권리·예산·홀드아웃 분리·중단 조건을 사전등록한다. 새 기술/교사마다 훈련하지 말고 단순 대조군보다 이득 입증 시에만 확대한다. 제안된 상한은 비용 승인 아님. 실측 없는 성공 주장 금지.

## FC-01 지속 추격 지침 (2026-12-08)
[FRONTIER_CONTINUITY.md](FRONTIER_CONTINUITY.md)를 관련 연구 전 확인. 최신 참조군과 RENAT의 과제별 격차를 측정해 실제 이득이 있는 적법한 교사/기술만 선별. A(기존 모델 발전)와 B(선택적 기반 갱신)는 비용·회귀·권리·계보 검증으로 결정. 새 모델 소식마다 학습하거나 별도 상시 서비스/에이전트/기억을 생성하지 않는다. 현재 기준 우위·모델 단독 우위는 독립 실측 없이 주장 금지. 기존 체크포인트와 평가 잠금·예산·승인 유지.

## 현행 최종 검토 적용 지침
2026-12-06 최종 외부 검토 반영. 기존 Genesis, Clean Start, 독립화 목표, 권리·승인·잠금 평가 및 역사 기록 유지. 아래 현행 정책은 이전 일정/시간 목표/고정 장비 해석과 충돌할 경우 우선한다. 문서 반영이지 구현/학습/실측 완료가 아니다.
[공동 결정](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/DECISIONS.md), [P0~P5](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ROADMAP.md), GENESIS/HARDWARE/LEARNING/EVALUATION/CAPABILITY_SYNTHESIS 우선 확인. P1 AI 없는 A 기본 루프 이전에 본격 LCE/ACS를 강제하지 않는다. A/B 우선·C/D 승인/상한, pin 충돌 대기 및 정본 보존. 고비용 장기 연구 유보, 저비용 독립 연구 허용; 모델 단독/시스템 성능과 실제 측정 분리. 기존 승인 범위를 확대 해석하거나 실측/설치/학습 미실행을 완료로 기록 금지. 양쪽 contract version/fixture 검증 및 실제 결과 기반 승격.

---


**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.

이전 계획 실행을 중단하고 먼저 GENESIS.md, ROADMAP.md, MIGRATION.md(research/development-plan), 관련 현행 문서만 읽는다. 기존 결과/실패/미커밋 변경과 체크포인트를 보존. 강제 reset/push, 무단 삭제/비용/다운로드/외부 전송 금지. 최신 main에서 새 genesis 작업 브랜치를 생성하고 신규 구현한다. 이전 브랜치를 병합하지 말고 연구 결과만 참조한다.
ICP: 능력 최대화와 중복/상시 복잡성 최소화; 재사용 우선. Intelligence Continuity: 출처/권리/해시/평가/rollback. Progressive Model Independence: 외부 가중치와 독자 가중치 구분, 점진적으로 구조/학습 통제. 모든 예술의 창작 및 공통 UCR/IR, 직접 편집 유지. Table 저장소를 무단 변경하지 않는다. 모델/기술 설치는 실측과 적법성 확인 후. 가설/계획/실측 구분. 평가기와 잠금 데이터 수정/학습 금지. 연구 에이전트는 격리된 실험 권한만, 운영 모델 스스로 권한 변경/배포 금지. 사용자의 기존 승인 경계를 준수. 자원 부족 시 실제 가능한 검증 수행 후 차단 원인과 재현 명령 기록. 회사 운영/조직 시스템 범위 밖.

## 2026-12-05 LCE-01
[RENAT AI 확장 능력](CAPABILITY_SYNTHESIS.md) 및 연결된 Table V2 공통 계약을 읽는다. 단일 AI 합성 루프, 기존 Creative IR/UCR/Code Mode/Experience 재사용. 외부 도구는 선택적 실행 자원. 새 상시 에이전트/중복 저장소·하네스 금지. 미지 라이브러리 실제 통합과 직접 편집 LCE-001, 독립 검증 및 시간/비용/권리 기록. 문서 공동 변경은 사용자 승인됨; 이후 코드/설치/외부 전송/비용/권한은 기존 승인 범위 준수. private 자료를 public Table 저장소에 복제 금지.

## V2-NATIVE-01 책임 경계
개방형 진화와 역설계는 RENAT AI의 연구·합성 책임이다. Table은 독자 실행·직접 편집과 검증 근거를 제공한다. 분야별 연구의 예시를 기본 제품 기능으로 요구하지 않는다. [AI 역할](CAPABILITY_SYNTHESIS.md) · [UCE 현행 설계](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md).

## ACS-01 통합 지침
[AI 책임](ADAPTIVE_CREATIVE_INTELLIGENCE.md) 및 공통 ACS-01/AQB-001을 따른다. 고정 미적 파라미터 강제, 자동 작품 변경, 사용자 pin 의미 변경, 별도 에이전트/기억/실행기 금지. 실제 관측/예측 구분, 원시 직접 편집·AI 단절·숙련도 보존, 권리/예산/검증 유지. ACS 효과와 전문 품질은 독립 인간 평가 없이는 주장 금지.
