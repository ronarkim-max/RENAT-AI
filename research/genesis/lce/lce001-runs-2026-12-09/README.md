# LCE-001 holdout v0 — Qwen3.5-4B, synth-v3.1, 2026-12-09

조건: 컨테이너 CPU 2스레드, llama.cpp b12977, `-np 1 -c 8192`, no-think, temperature 0.2, max_tokens 3000, 과제당 최대 3회 시도. 과제 파일 sha256 4ec551e8…(사전등록 44adced). 이 holdout은 참조 해법이 저장소에 있으므로 **개발/진단 세트**다(HANDOFF §5). 모델과 생성 모듈은 저장소를 볼 수 없었다. 모델 프롬프트에는 숨김 검사가 없고, 모듈은 샌드박스에서 실행됐다.

| 과제 | 실행 1 | 실행 2(재개) | 숨김 검사 |
|---|---|---|---|
| graph_ws_clustering (networkx) | 실패 3/3 (관측 clustering=0을 고치지 못함) | — | — |
| dsp_butter_lowpass (scipy) | 실패 3/3 (`sosfilt_zi` 오용, 배열 모양 오류) | — | — |
| chaos_lorenz_points (numpy) | creative-ready(2회) | — | **2/4 실패**: 방정식 자체가 틀림(σ 대신 ρ, 다른 미분방정식). 자체 시험이 약해서 통과했다 |
| geom_buffer_area (shapely) | **creative-ready(2회), 숨김 검사 2/2 통과** | 실패 3/3 | 재검증 2/2 통과(12-09). 단 `vertices` 출력 계산이 틀렸다(len//2). 숨김 검사는 area만 본다 |
| stoch_gillespie_decay (numpy) | (서버 OOM으로 중단) | 실패 3/3 (초기 개수 1000 불일치) | — |

**RENAT AI 합성 독립 통과: 1건 / 5과제**(geom_buffer_area 실행 1). 같은 과제 재실행은 실패해 재현성이 낮다. 이 결과는 개발 세트 기준이며, 독립 판정 holdout v1은 아직 없다. 통과 모듈은 `verified-pass/`에 있다(모듈 해시 4d6194b4…, trust=ai-generated, Qwen 4B 작성).

실행 메모:
- 서버 OOM 원인은 llama.cpp b12977의 RAM 프롬프트 캐시 기본값 `--cache-ram 8192`(8 GB cgroup 초과)다. `--cache-ram 0`으로 해결했고, anon RSS는 3.7–4.1 GB에서 안정적이었다.
- **실행 오류(개발 에이전트):** OOM을 4번째 과제 중단으로 잘못 읽고 geom_buffer_area를 재실행하면서 실행 1의 작업 폴더를 지웠다. 통과 모듈은 콘텐츠 주소 레지스트리 사본으로 복구했다(해시 일치). 결과 jsonl에는 두 실행이 모두 남아 있다.
- 하네스 관찰(v4 후보): 모델이 프롬프트 skeleton의 예시 포트 이름 `x`/`y`를 그대로 쓰는 경향이 있다(geom 실행 2의 시도 1–2).
