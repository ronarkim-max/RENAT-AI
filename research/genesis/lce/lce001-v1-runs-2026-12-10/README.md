# LCE-001 AI holdout **v1** (독립 판정 세트) — Qwen3.5-4B, synth-v3.2, 2026-12-09~10

사전등록: `../lce001-ai-holdout-v1.json` (sha256 c06fd06b…, 커밋 d486e68). 이 세트로 모델을 실행하기 전에 등록했고, 참조 해법은 저장소 밖에 있다. 조건은 v0와 같다: 컨테이너 CPU 2스레드, llama.cpp b12977 `-np 1 -c 8192 --cache-ram 0`, no-think, temperature 0.2, max_tokens 3000, 최대 3회 시도.

| 과제 | 결과 | 시도 | 시간 | 숨김 검사 | 마지막 실패 |
|---|---|---|---|---|---|
| wavelet_energy (PyWavelets) | **독립 통과** | 1 | 3.8분 | 3/3 | — |
| symbolic_taylor (sympy) | 실패 | 3 | 29.4분 | — | 없는 API `sympy.Series` import, 그 뒤 값 오류, JSON 깨짐 |
| ks_pluck (numpy DSP) | 실패 | 3 | 11.6분 | — | 출력 길이 오류 |
| rule30_center (CA) | creative-ready지만 **오답** | 3 | 12.3분 | 0/2 | 비트 연산 오류(2, 4, 8, 16…) |
| grid_dijkstra (알고리즘) | 실패 | 3 | 22.2분 | — | skeleton 예시 포트명 `y` 누출 |

**RENAT AI 합성 독립 통과율(v1): 1/5 = 20%.** 모델은 Qwen3.5-4B Q4_K_M, 하네스는 synth-v3.2다.

모델 단독 능력이 아니라 이 하네스(라이브러리 실제 API introspection, 격리 self-test, 관측값 피드백, 수리 2회)를 포함한 시스템 성능이다. 사전학습 노출 여부(PyWavelets 등)는 통제하지 않았다.

관찰:
- creative-ready 판정 2건 중 1건은 숨김 검사에서 오답이었다. v0에서도 lorenz가 그랬다. 자체 시험은 정답성의 충분조건이 아니다.
- skeleton 예시 포트명 `x`/`y` 누출이 v0·v1 합쳐 4회 관찰됐다. 하네스 v4 수정 대상이며, v0(개발 세트)에서만 비교한다.
