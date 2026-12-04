# PC 런북 — GTX 1660 SUPER 6GB / RAM 16GB (실행 대기)

모든 단계는 사용자 PC에서 실행한다. **모델 다운로드는 승인 대상**이다(2.9–9.3GB).

## 0. 준비
- NVIDIA 드라이버(CUDA 12.x 지원 버전). `nvidia-smi`에서 GTX 1660 SUPER와 CUDA 버전을 확인한다.
- Python 3.11+ : `pip install numpy jax cryptography jsonschema` (Studio·평가). JAX는 seq 연구 체크포인트용이며 Studio 기본 동작에는 필요 없다.
- 이 저장소 `genesis/g2-lowend` 브랜치.

## 1. llama.cpp (CUDA)
- Windows: llama.cpp GitHub Releases의 `win-cuda-12.x-x64` zip(같은 버전의 cudart zip 포함)을 받아 `C:\renat\llama.cpp`에 푼다.
- Linux: `cmake -S llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j`
- 확인: `llama-server --version`, `llama-bench --list-devices` → "compute capability 7.5"

## 2. 모델 (승인 후)
| 순서 | 모델 | 파일(추정) | 비고 |
|---|---|---|---|
| 1 | Qwen/Qwen3.5-4B (Apache-2.0) GGUF Q4_K_M | ~2.9GB | 공식 GGUF가 없으면 `convert_hf_to_gguf.py` + `llama-quantize Q4_K_M` |
| 2 | Qwen/Qwen3.5-9B IQ3_XXS | ~3.8GB | imatrix 양자화 권장, 변환 명령 기록 |
| 3 | NVIDIA Nemotron 3.5 Bolt E4B 4GB (OpenMDW-1.1) | ~4.1GB | 라이선스 파일 보관 |
| 4 | Qwen/Qwen3.6-35B-A3B IQ2_XXS | ~9.3GB | MoE 연구, RAM 16GB 경계 |
다운로드 후: `sha256sum *.gguf > SHA256SUMS`(Windows: `Get-FileHash`). 저장소 revision과 함께 `research/model-lineage.md`에 기록한다.

## 3. 실행
```bash
python -m genesis pc-plan --model qwen3.5-4b --quant Q4_K_M --ctx 16384 --gguf <path>   # llama-server 명령 출력
scripts/pc/start_renat.ps1   (Windows)   |   GGUF=<path> scripts/pc/start_renat.sh   (Linux)
```
Studio 상단에서 모델을 `local-llm`으로 바꾼다. 실패하면 오프라인 계획자로 자동 복귀한다.

## 4. 측정 (기록 필수)
```bash
python scripts/pc/calibrate.py --bench <llama-bench> --gguf <path> --model qwen3.5-4b --quant Q4_K_M
# MoE: --n-cpu-moe 를 16 20 24 28 32 로 바꿔가며 반복, 가장 빠르면서 로드되는 값 채택
python scripts/pc/calibrate.py --bench <llama-bench> --gguf <35b.gguf> --model qwen3.6-35b-a3b --quant IQ2_XXS --n-cpu-moe 24
python -m genesis bench --planner openai --url http://127.0.0.1:8080/v1 --model local --out var/pc/bench-qwen3.5-4b.json
nvidia-smi --query-gpu=memory.used --format=csv -lms 500 > var/pc/vram.csv   # 별도 창에서, 벤치 중
```
보고할 값: 생성/프롬프트 tok/s, 최대 VRAM, V2 점수·tier·유효율(JSON 위반·IR 거부), 대화 품질 메모(한국어 포함).

## 5. 첫 독자 가중치 (renat-derived QLoRA)
1. Studio에서 작품을 평가하고 좋은 작품을 골라, 사람이 **자기 PC에서** 키를 만든다: `python -m genesis keygen --out ~/.renat/approver.key --id human:<이름>`
2. 신뢰 루트를 저장소 밖에 만든다(`~/.renat/trust/approvers.json`, 권한 600). `RENAT_TRUST_ROOT`와 `RENAT_TRUST_ROOT_SHA256`을 설정한다.
3. 큐레이션 서명 → `datasets.export_training_jsonl` → `python scripts/pc/qlora_train.py --dry-run --data ...`
4. `python scripts/pc/qlora_train.py --base Qwen/Qwen3.5-4B --revision <sha> --data ... --out var/pc/lora-0001` (FP16, BF16 없음)
5. LoRA 적용 모델로 V2를 다시 측정하고 기준 모델과 클러스터 bootstrap으로 비교한다. 후보 등록과 승격은 서명으로만 한다.
