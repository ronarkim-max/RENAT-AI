# synth-v4 on the v0 dev set (partial) — 2026-12-10

조건은 v3.1/v3.2와 같다: Qwen3.5-4B Q4_K_M, 컨테이너 CPU 2스레드, no-think, 최대 3회 시도. 하네스는 synth-v4(78a562f)다.

| 과제 | v3.1 (12-09) | v4 (이번) |
|---|---|---|
| graph_ws_clustering | 실패 | 실패: 1차 비JSON, 이후 `random.Random(seed)`에 numpy seed를 넣어 실패 |
| dsp_butter_lowpass | 실패 | 실패: scipy `sosfilt_zi` 인자 오용 |
| chaos_lorenz_points | creative-ready(오답) | 실패: **`OUT_PORT`를 그대로 반환**, 이후 JSON이 깨짐 |
| geom_buffer_area | 독립 통과(2회 중 1회) | 미완료: 컨테이너 재시작으로 소실 |
| stoch_gillespie_decay | 실패 | 미완료: 컨테이너 재시작으로 소실 |

**판정: v4는 채택하지 않는다.**
- 자리표시자 이름도 그대로 복사됐다(`OUT_PORT`). 예시 이름을 바꾸는 것만으로는 누출이 해결되지 않는다.
- 완료한 3과제에서 v3.1보다 나은 결과가 없다.
- 표본이 작아서(3과제, 1회) 두 하네스의 우열도 판정할 수 없다.

하네스를 더 고치기보다 이 오류 유형(포트 계약 위반, 라이브러리 API 오용)을 모델이 검증된 사례에서 배우게 하는 FC-02 T1 경로를 우선한다.

운영 문제: 이 세션의 클라우드 컨테이너가 01:08, 08:10, 08:4x에 재시작돼 장시간 CPU 실행이 두 번 끊겼다. 장시간 실행은 PC 실행기로 옮긴다.
