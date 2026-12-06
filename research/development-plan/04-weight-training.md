# 가중치 발전 및 독자 신경망 (G3~G6)

## 현행 가중치 실험 우선순위
[LEARNING](../../LEARNING.md) 적용. 좁은 검증 가능 궤적 SFT/QLoRA 및 독립 ablation 우선, 조건부 RLVR/GRPO, 적응 추론과 경량화. 파생 가중치·계보 단계 자체를 지능 향상으로 보고 금지. 6GB 스모크 중심; 고비용 학습/구조 개조는 제품·데이터·자원 증거 기반 유보, 저비용 가설 연구 유지.

---


현행 상위 계약: [Genesis](../../GENESIS.md) · [로드맵](../../ROADMAP.md) · [기술 포트폴리오](TECHNOLOGY_PORTFOLIO.md) · [전환](MIGRATION.md). 이전 명세는 Git 커밋 06e03d8166194fd8e553b6fab619b33cc06edccb에서 보존한다. 아래 내용은 신규 실행 계약이며 실험 완료 보고가 아니다.

기존 0.1 LoRA는 권리 검토 및 재현 자료로 보존한다. 신규 훈련은 권리 확인된 Experience manifest와 고정 평가를 사용. Qwen 어댑터를 다른 아키텍처로 직접 옮기지 않는다.
- 단일 학습 경로: 선정 모델의 공식 지원 환경, NeMo/PEFT 등 실제 호환 기준. BF16 원본과 추론 양자화본 구분. 20-step 스모크: 유한 loss/gradient, 변경 대상 확인, 동결 대상 확인, 저장/재개/로드/롤백. 필요시 QLoRA/Unsloth/KT-FT 비교; 대형 모델 학습은 승인된 자원에서만.
- 검색/도구/프롬프트 대비 SFT/LoRA 가중치 효과 입증. 다음 DPO/RLVR/CPT/전체 갱신은 실패 유형과 데이터 품질/권리로 결정. replay 및 기존 능력 회귀 필수. GaLore/APOLLO는 전체 갱신 메모리 병목에서 실험.
- Sleep/SEAL을 한 consolidation 단계로 통합: 활동 경험→권리/품질 선별→학습 후보→격리 업데이트→잠금 평가→승격 또는 폐기. 상시 학습 및 미검증 자기 데이터 반복 강화 금지.
- 구조 개조: 작은 호환 모델에서 MergeKit/task vector/model editing/DUME/upcycling의 품질 및 간섭을 비교. sparse/latent 전문가 및 모달리티 표현의 추가 효과 검증. 독자 아키텍처 변경 시 정확한 텐서·토크나이저·라우터 초기화와 회귀를 기록.
- 장기: 새로 초기화한 자체 모델을 적법한 사전학습/증류로 발전. 기존 모델의 능력 완전 계승은 보장하지 않는다. OLMo/Parameter Golf/DiLoCo는 학습 체계 연구의 후보.
모델 ID, 부모, 코드/data/hash, 환경, 시드, checkpoint, 평가·권리·rollback을 Release 레지스트리에 저장. 실제 가중치는 Git 밖에 둔다. 전체 학습·독립 기반은 별도 성숙도 증거로 명명한다.
