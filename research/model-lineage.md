# 모델 발전 이력

> **2026-12-04 현행 개정:** 계획 항목 nemotron-bolt-74b-candidate: 외부 기반, revision/hash/license pin 미완료, 추론/학습 미실행. 실측·권리·승격 통과 후 새 파생 ID 등록. 0.1 계보는 renat-0.1 브랜치 보존. [통합 전환 명세](development-plan/FOUNDATION_TRANSITION_2026-12-04.md).


현재 RENAT AI 자체 체크포인트 없음. RI-001은 합성 어댑터의 상태 재현, RI-002는 읽기 전용 지식 코어다. 어느 것도 모델 체크포인트가 아니다.

향후 기록: 모델 ID · 이전 버전/기반 가중치 ID와 라이선스 · 학습 데이터 매니페스트 버전/해시 · 코드 커밋 · 하이퍼파라미터·시드 · 체크포인트 위치/해시 · 비교 평가 · 승인/한계 · 되돌릴 버전. 외부 평가 모델은 기준선과 실험 모델로 구분한다.


## Genesis 계보 정책
기존 계보는 역사 기록으로 보존. Nemotron 74B는 G1 첫 후보이며 아직 실제 선정/훈련/승격되지 않았다. renat-0.1 및 renat-0.1-cwi 브랜치의 실제 결과와 권리 미결은 별도 검토·재현한다. 새 Release에는 모델 부모/가중치·데이터·권리/코드/평가/rollback을 명시. [학습 계약](../LEARNING.md).

## Genesis 계보 기록
| 모델 ID | 계보 | 부모/외부 가중치 | 데이터 manifest | 체크포인트 SHA-256 | 상태 |
|---|---|---|---|---|---|
| renat-genesis-tiny-0001 | self-initialized | 없음 | content `eee65478…a84076` (oracle, self-generated) | `22782705e8ecaab26ab8d28702c87cd62db9424cf91e2293ede6c0997a542050` | 후보(사람 승인 전, active 아님). 코드 genesis/g0, seed 0, 400 step, numpy float64. 재생성: `python -m genesis g0` |
| nemotron-bolt-74b-candidate | external | nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-* (revision/hash 미고정) | — | — | 미실행 |
| renat-genesis-seq-0001 | self-initialized | 없음 | plandsl.training_pairs(3000, seed=1), 잠금 V2와 4-gram 중복 0 | `e751a0b971e3af33792c55437c9bead61b21338cb0df9315bda670066282b023` | 연구 체크포인트(후보 미등록). JAX CPU, d128×3층, 637,440 파라미터, 1500 step |
| renat-genesis-latent-base (실험용) | self-initialized | 없음 | latent.dataset(6000, hops 2–4, seed 0) | 실험 내 해시 고정(base 불변 확인) | 실험 전용, 저장 안 함 |
| ext-qwen3.8-27b / ext-nemotron-3.5-bolt-74b | external | 템플릿만(revision 미고정) | — | — | 미실행, 매니페스트 검증이 미고정을 거부 |
| local-llm (PC) 후보: Qwen3.5-4B / 9B, Gemma 4 E4B, Nemotron 3.5 Bolt E4B | external | 공식 저장소, revision·SHA-256 다운로드 시 고정 | — | — | 미실행(승인·PC 대기) |
| renat-derived QLoRA-0001 (계획) | renat-derived | Qwen3.5-4B@<rev> + LoRA r16 | 서명 큐레이션 export JSONL | — | 미실행, scripts/pc/qlora_train.py |
