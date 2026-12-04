# 모델 발전 이력

RI-001은 합성 어댑터의 상태 재현, RI-002는 읽기 전용 지식 코어이며 모델 체크포인트가 아니다. 외부 평가 모델은 기준선과 실험 모델로 구분한다.

| 모델 ID | 부모 · 라이선스 | 데이터 매니페스트 | 코드 · 설정 | 산출물 해시 | 평가 | 상태 · 되돌릴 곳 |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3-0.6b-base` (외부) | Qwen/Qwen3-0.6B@167b8104 · Apache-2.0 | — | — | `f47f7117…874b` | B0/B1 ([RAI-E001](rai-e001-renat-0.1.md)) | 기준선 |
| **`renat-0.1-lora`** | qwen3-0.6b-base | creative-bench-v0.1 학습 384사례, 순서 해시는 `run_manifest.json` `train_manifest_hash` | `experiments/train.py`, r16/α32, lr 2e-4, 96갱신, 시드 7 | 어댑터 `29bd288f…7cee` · GGUF q8_0 `b1ef06c0…3254` | 잠금 96: 의도 0.84, 전이 0.58, 전 항목 0.24 (B1 대비 +0.44/+0.38/+0.24) | **내부 연구 후보**. 되돌릴 곳: 기반 모델 |

파일 위치: 작업 공간 `/home/claude/runs/renat-0.1/`(어댑터·옵티마이저 상태·학습 로그·`run_manifest.json`), `/home/claude/runs/export/`(병합본·GGUF). Git에는 해시와 설정만 둔다. 작업 공간 파일은 최대 30일 유지되므로 사용자 PC로 옮긴 사본이 장기 보관본이다.
