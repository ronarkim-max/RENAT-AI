# Genesis 통합 개발 계획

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
[Creative World Intelligence](CREATIVE_WORLD_INTELLIGENCE.md)는 공통 창작 세계의 상세 계약이다. G0를 먼저 확인하며 G1 자원 확보 전에도 G2 계약·소형 검증을 병행한다. 기존 Qwen 0.1/CWI 결과는 보존·재현하고 이전 구현 계획은 그대로 계속하지 않는다.
