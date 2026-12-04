# G1 실행 런북 — Nemotron 3.5 Bolt / Qwen3.8-27B 실제 연결 (준비 완료, 실행 보류)

상태: 어댑터·평가 환경·명령은 이 저장소에서 **스텁 서버로만** 검증했다. 실제 모델은 GPU가 없어 한 번도 실행하지 않았다. 아래의 자원 수치는 외부 자료 기반 **추정**이며 RENAT 실측이 아니다. 모델 다운로드(수십 GB)는 사용자 승인 대상이다.

## 1. 공통 원칙
- 외부 모델은 `genesis.backends.OpenAICompatBackend` 하나로만 연결한다(llama.cpp `llama-server` / vLLM 공통 OpenAI 호환 API, JSON-schema 제약 출력). 출력은 `compile_plan` IR 게이트를 통과해야만 실행된다.
- 기본은 loopback만 허용. 원격 엔드포인트는 `--allow-remote`(= 외부 전송 승인 필요).
- 매니페스트(`backends.manifest_template`)의 `<revision>`과 가중치 SHA-256은 **다운로드 직후 실제 값으로 고정**해야 하며, 그 전에는 `ModelManifest.validate`가 외부 모델의 upstream 미고정을 거부한다.
- 평가: 동일 Bench V2, 동일 시드, temperature 0. 결과는 `python -m genesis grade`(신선 프로세스, self-test, 이중 채점)로만 기록.

## 2. 추론 — 로컬 RTX 3090 24GB (local-3090 프로파일)
```bash
# (승인 후) 공식 저장소에서 revision 고정 다운로드
huggingface-cli download nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --revision <commit> --local-dir models/bolt
sha256sum models/bolt/*.gguf > models/bolt/SHA256SUMS      # → 매니페스트 weights_sha256
git clone https://github.com/ggml-org/llama.cpp && cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON && cmake --build llama.cpp/build -j
llama.cpp/build/bin/llama-server -m models/bolt/<file>.gguf -c 8192 -ngl 99 --host 127.0.0.1 --port 8080 --jinja
# RENAT 평가 (예측은 샌드박스 밖 네트워크가 필요하므로 이 단계만 신뢰 프로세스에서 실행하고 계획 파일로 저장)
python3 -m genesis bench --planner openai --url http://127.0.0.1:8080/v1 --model bolt --manifest nemotron-bolt-74b --out var/g1/bench-bolt.json
```
Qwen3.8-27B: 공식 `Qwen/` 조직 저장소만 사용. 공식 GGUF가 없으면 `convert_hf_to_gguf.py` + `llama-quantize Q4_K_M`으로 직접 변환하고 변환 명령·해시를 계보에 기록. 비공식 재업로드 GGUF는 해시 대조 없이는 사용 금지.

## 3. 자원 요구량 (추정, 실측 전)
| 작업 | 모델 | 최소 장비 | 근거/불확실성 |
|---|---|---|---|
| 추론 텍스트 | Bolt 74B-A9B 24GB 빌드 | RTX 3090 24GB + RAM 64GB | 텍스트 전용 약 23.8GB, 비전 구성요소 약 1.7GB 별도라는 보도 → 24GB에서 비전 포함 불확실, 컨텍스트 여유 작음 |
| 추론 | Qwen3.8-27B Q4_K_M | 24GB GPU | 4-bit 약 17GB 보도, KV 여유 있음 |
| 추론 대안 | 둘 다 BF16 (vLLM) | 80GB급 1–2장 (임대) | 비용 승인 필요 |
| LoRA 스모크 | Nemotron 3.5 Bolt E2B (NeMo AutoModel PEFT 레시피 문서 존재) | 24GB 1장 추정 | 문서상 `--nproc-per-node 2` 예시 → 1장 가능 여부 미확인 |
| LoRA/QLoRA | Qwen3.8-27B | QLoRA 24GB 경계, BF16 LoRA 80GB급 | NeMo AutoModel에 Qwen3.8-27B 미세조정 문서 확인 |
| 학습 | Bolt 74B | 미확인 | 74B Bolt 학습 레시피를 조사에서 찾지 못함 → G1 미결 |

## 4. 학습 명령 템플릿 (실행 전 공식 문서의 정확한 키로 갱신)
`research/genesis/g1-templates/qwen3.8-27b-lora.yaml`, `bolt-e2b-lora.yaml` 참조. 데이터는 반드시 `ExperienceRegistry.training_manifest()`(권리·검증·가족 누출 차단)에서 내보낸 JSONL만 사용하고, Bench V2 잠금 brief와의 n-gram 누출 검사(`plandsl.leak_check`)를 통과해야 한다.

## 5. G1 판정 절차 (사전 등록)
1. 동일 Bench V2에서 null / keyword(저자 오염 기준선) / seq-0001 / Bolt / Qwen 비교, 가족 클러스터 bootstrap 95% CI.
2. 실측 기록: 토큰/초, 지연 p95, 최대 VRAM(`nvidia-smi --query-gpu=memory.used --format=csv -lms 500`), 실패율(JSON 위반·IR 거부).
3. Hybrid Latent Reasoning 재현: 동결 모델에서 CoT vs Soft Thinking(+Gumbel) — 동일 토큰 예산, 정확도와 계산량. 소형 실험의 결론을 대형 모델로 가정하지 않는다.
4. 승격 없음: G1은 후보 선정까지. 승격은 서명 승인 절차(`python -m genesis approve`, 사람의 개인키)로만.
