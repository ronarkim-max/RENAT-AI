# LCE-001 AI holdout 실행 원본 — 2026-12-05

모델: Qwen3.5-4B Q4_K_M (ggml-org@8d43d97, sha256 217002fa…), llama.cpp b12977 CPU 2스레드, 컨테이너(2 vCPU, 8 GB), no-think. 과제: `../lce001-ai-holdout-v0.json` (사전등록 커밋 44adced).

| 파일 | 하네스 | 내용 |
|---|---|---|
| run-qwen4b-cpu-harness-v0.* | synth-v0 | graph_ws_clustering 실패 3/3 (프롬프트 결함) |
| run-qwen4b-cpu-harness-v1-aborted.* , modules-harness-v1-aborted/ | synth-v1 | 첫 과제 시도 2에서 중단 (self-test 형식 처리 결함) |
| run-qwen4b-cpu-harness-v2-aborted.* , modules-harness-v2-aborted/ | synth-v2 | 첫 과제 실패 3/3 후 중단 (실패 메시지에 관측값 없음) |
| run-qwen4b-cpu-v3.* , modules-harness-v3/ | synth-v3 | 첫 과제 실패 3/3, 둘째 과제 중 llama-server OOM(cgroup)으로 실행 종료 |
| experience.jsonl | — | 실행별 경험 레지스트리 기록 |

`modules-*`의 module.py는 **Qwen 4B가 생성한 코드**(trust=ai-generated)다. 통과한 과제는 없다(독립 검증 0건).
