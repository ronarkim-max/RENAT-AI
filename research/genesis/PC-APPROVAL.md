# D-PC-EXECUTION-2026-12-04 — 로컬 모델 실행 승인

사용자 지시: "승인과 허가가 필요한건 허가해" (G2-lowend 보고 직후). 로컬 실행에 필요한 무료 다운로드 및 실험을 승인한다. 별도의 반복 확인 없이 아래 범위에서 개발을 진행한다.

- 첫 단계 Qwen3.5-4B Q4 GGUF 다운로드, 로컬 llama.cpp/CUDA 및 필요한 무료 의존성 설치, 현재 PC의 성능·VRAM·RAM·디스크 실측, Studio 연결, Creative Bench V2 및 한국어·창작 과제 검증 승인.
- G2-lowend/PC-runbook에 등록된 9B, E4B, 14B, 35B 후보의 무료 다운로드 및 비교 연구도 필요성·호환성·디스크 여유가 확인될 때 승인. 하나씩 실행하고 현재 PC에서 작동하는 기본 모델을 먼저 확보한다. 공식 출처, 정확한 revision, 라이선스, 해시를 확인한다. 안전한 모델 포맷과 검증된 런타임만 사용한다. 모든 후보를 무조건 다운로드할 필요는 없다.
- 권리 확인 및 사람 큐레이션 절차를 통과한 데이터로 FP16 QLoRA 및 학습 스모크, 평가·회귀검증·후보 등록 승인. 사용자 서명이나 인간 미학 판단을 에이전트가 대신하지 않는다. 평가기/홀드아웃 보호와 릴리스 승인 체계 유지.
- Windows/WSL의 실제 접근이 가능하면 PC 런북을 실행한다. 공간 확인 후 기존 모델/캐시를 재사용하고 여유 있는 드라이브를 사용한다. 접근 불가·네트워크 차단은 그대로 보고하며 실행했다고 주장하지 않는다. 차단을 우회하기 위해 보안 정책을 해제하지 않는다.
- 기존 승인 범위는 유지한다. 유료 GPU 임대·장비 구매·유료 API·외부 데이터 전송·개인 파일 삭제·신뢰 루트 변경·스킬 등록은 이 승인에 포함하지 않는다.
- 기존 G2-lowend 브랜치 및 잠금 평가·실험 기록을 보존하고 최신 main의 본 승인만 반영하여 개발을 이어간다. 강제 push/reset 금지.

승인은 실행 허가이며 모델 다운로드, 설치, 실측, 학습 또는 승격 완료 증거가 아니다.

## 2026-12-12 22:32 — percept-eval (user approval)
- The genesis subcommand `percept-eval` is added to the runner allowlist.
- Scope: the pre-registered local synthetic-data evaluation only (S-PERCEPT, `research/genesis/percept-2026-12-12/PREREGISTRATION.md`).
- Not allowed: external transfer, extra cost, locked-material access, or wider permissions for any other command.
  - Its `--cli` option (frontier comparison) is out of scope for this approval and will not be used.

## 2026-12-13 17:24 KST user approval
- HF downloads: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` (+DFlash drafter), `ggml-org/gemma-4-E4B-it-GGUF` (audio mmproj), `unsloth/Qwen3.5-9B-GGUF` (UD-IQ3_XXS). URL prefix added: `huggingface.co/unsloth/Qwen3.5-9B-GGUF/`.
- Pyscript `scripts/pc/adapter_tools.py` (offline CPU merge, local only).
- Genesis subcommand `causal-eval` (local only).
- Non-commercial assets (Music Flamingo, MuQ, SongEval): **only** for independent research and evaluation the licence allows. Distillation, feature transfer or derived training into commercialisable RENAT only where those rights are clearly confirmed.
