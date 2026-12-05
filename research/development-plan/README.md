# Genesis 통합 개발 계획

**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.


현행 상위 계약: [Genesis](../../GENESIS.md) · [로드맵](../../ROADMAP.md) · [기술 포트폴리오](TECHNOLOGY_PORTFOLIO.md) · [전환](MIGRATION.md). 이전 명세는 Git 커밋 06e03d8166194fd8e553b6fab619b33cc06edccb에서 보존한다. 아래 내용은 신규 실행 계약이며 실험 완료 보고가 아니다.

기존 1~7단계를 독립 설치·개발 트랙으로 실행하지 않는다. 번호별 파일은 4계층의 책임과 G0~G6 검증을 구체화하는 참조 명세다. 공통 코드·데이터·평가·런타임은 한 벌만 유지한다.
| 문서 | 책임 | 게이트 |
|---|---|---|
| [01 창작 지능](01-creative-intelligence.md) | Intelligence Core/Creative World의 추론과 탐색 | G1/G2 |
| [02 경험과 평가](02-dataset-evaluation.md) | Experience 및 공통 검증 | G0~G4 |
| [03 기반 모델](03-foundation-models.md) | Core/Compute 모델 선택 | G1 |
| [04 가중치 발전](04-weight-training.md) | Evolution/Compute 학습과 독립화 | G3~G6 |
| [05 창작 세계](05-multimodal-creation.md) | Creative World | G2 |
| [06 통합](06-integration.md) | 단일 코어·작품 계약·런타임 | G0/G2 |
| [07 자율 연구](07-autonomous-research.md) | Evolution/Compute 제한된 연구 | G4/G5 |
[Creative World Intelligence](CREATIVE_WORLD_INTELLIGENCE.md)는 공통 창작 세계의 상세 계약이다. G0를 먼저 확인하며 G1 자원 확보 전에도 G2 계약·소형 검증을 병행한다. 기존 Qwen 0.1/CWI 결과는 보존하되 새 소스와 테스트로 구현을 시작한다. 이전 브랜치 병합은 하지 않는다.

## 2026-12-05 공동 확장 계약
[Capability Synthesis](../../CAPABILITY_SYNTHESIS.md)는 01/02/05/06/07의 공통 선행 계약이다. 별도 개발 트랙/플랫폼을 추가하지 않고 G0/G2의 동적 모듈·직접 편집·미지 분야 검증 및 G3/G4 경험 학습에 편입한다. G1과 Clean Start는 유지한다.
