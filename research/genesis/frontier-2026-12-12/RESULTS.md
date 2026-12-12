# 프런티어 비교 결과 (진행 중)

## 실행 1 (12-12 14:45) — 하네스 결함으로 무효
- **Claude Opus 5.5(`claude -p`, 구독), 잠금 V2 D:** 유효 0/36.
  - 원인: 도구를 `--disallowedTools "*"`로 막자 구조화 출력용 도구까지 빠졌다. 그래서 `--json-schema`가 무시되고 산문 응답만 왔다(35건 "not JSON").
  - 1건은 Windows 임시 폴더 정리 경합이다.
  - 비교 결과로 쓰지 않는다. 파일은 `claude-opus-D.HARNESS-FAIL.json`으로 보존했다.
  - 이 실행에서 관측한 비용: 호출당 시간 중앙값 26.9 s, 입력 토큰 중앙값 23,781(Claude Code 기본 문맥 포함), 출력 중앙값 1,998. API 환산 $3.45(구독 한도에서 차감, 실제 과금 없음). 보고된 모델 `claude-opus-5-5`.
- **GPT-6.3 Astra(`codex exec`, Plus):** 사용자 Codex 설정의 로컬 MCP 서버 오류로 36건 모두 시작 전 실패했다(`*.INFRA-FAIL.json`).
- **수정:** 도구는 이름으로 막고, JSON 대체 추출을 넣고, 정리 오류를 무시한다. Codex는 `--ignore-user-config`를 쓴다. 두 모델 모두 재실행을 대기 중이다(PC 39418).
- 관찰: Claude Code 하네스의 기본 문맥(약 2만 토큰)이 신경망 단독 비교에서 입력 비용을 크게 부풀린다. Max의 API 크레딧(Messages API) 경로가 연결되면 엄밀성 보강용으로 다시 잰다.

## 실행 2 (12-12 15:29) — 잠금 Bench V2 조건 D(규칙, JSON 스키마), 같은 채점기
| 시스템 | 유효 | 점수 | 구조 / 매체 / 인과 / 속성 | 호출당 시간 | 자원 |
|---|---|---|---|---|---|
| **Claude Opus 5.5** (`claude -p`, 신경망+최소 공급자 하네스) | **32/36** | **0.639** | 0.89 / 0.86 / 0.73 / 0.39 | 16.7 s 중앙값(네트워크 포함) | 입력 32.5k 토큰/호출(CLI 기본 문맥 포함), 출력 653. API 환산 $2.39(구독 한도에서 차감, 과금 없음). 하드웨어 비공개 |
| RENAT 기반 Qwen3.5-4B, D | 5/36 | 0.087 | | 약 8 s | GTX 1660S 6GB, Q4_K_M 약 3GB VRAM, 비용 0 |
| RENAT 기반 + 타입 배선 T(시스템) | 13/36 | 0.184 | | | 같음 |
| RENAT T1c(학습) + T(시스템) | 14/36 | 0.271 | | | 같음 |
- **격차:** 점수 차는 Opus − RENAT 최선(T1c+T) = **+0.45**(가족 군집 95% CI 0.26–0.61). 유효 계획이 32 대 14다.
- 유효한 계획끼리 비교해도 Opus가 높다(기반 D와 둘 다 유효한 4건: 0.56 대 0.71).
- Opus의 실패 4건: 매체 입력 미연결 2, 런타임 KeyError 1, 없는 경로 1. RENAT과 같은 오류 종류이지만 빈도가 훨씬 낮다.
- **해석:** 이 과제(실행 검증 계획)에서 신경망 단독 격차가 크다. RENAT 시스템 하네스(T)가 격차를 일부 줄이지만, 신경망 능력 차이가 지배적이다.
- 크기와 비용 축은 다르다. 4B 로컬은 무료이고 오프라인이다. 프런티어는 구독 한도 안에서 호출당 약 $0.07(환산)이다.
- **GPT-6.3 Astra:** 측정하지 못했다.
  - 첫 시도는 사용자 Codex 설정 오류로 실패했다.
  - 두 번째는 "ChatGPT 계정에서 gpt-6.3-astra 미지원"이었다.
  - 세 번째(gpt-6.2-astra로 탐침)는 Plus의 Codex 사용 한도 소진으로 막혔다. 메시지는 "try again at Dec 19th, 2026 1:00 PM"이다.
  - 추가 크레딧 구매는 유료이므로 하지 않는다. Codex 한도는 사용자의 병렬 Codex 작업과 공유된다.
- 노출: 잠금 V2 브리프 36개가 Anthropic에 전송됐다(EXPOSED.md). 이후 이 세트의 프런티어 결과는 오염 가능성을 안고 해석한다.

## 확인: 잠금 평가 노출과 점수 집계 차이 (사용자 지시 16:07)
- **노출 범위 (기록 그대로):**
  - 잠금 Bench V2 브리프 36개가 Anthropic으로 전송됐다(12-12 14:45 무효 실행과 15:29 유효 실행, `claude -p`). 사용자 10:08 승인 범위 안이었다.
  - OpenAI로는 모델 응답 전에 모두 실패했다(미지원, 한도).
  - T3v3 평가 목표, sealed P1, holdout은 보내지 않았다.
  - 이후 잠금 자료의 외부 전송은 **승인 없이 하지 않는다.** 대기열에 그런 작업은 없다(16:10 확인).
  - A2 비평 파일럿은 작품 digest와 감각 측정만 보낸다(잠금 자료 아님).
- **같은 조건의 기반 모델 점수 차이:**
  - 잠금 V2 조건 D(규칙, 스키마, 무사고)의 기반 Qwen3.5-4B 결과가 12-09에는 유효 8/36·점수 0.1335, 12-11에는 5/36·0.0866이다.
  - grader 해시(8030a273)와 프롬프트 토큰(23,910)은 같다.
  - 차이는 3사례(F04 v0, F12 v0, F14 v1)에서 **모델 출력 자체가 달라진 것**이다. 서버 설정이 달랐다(12-09: 이전 서버 인자, 12-11: `-c 16384 --cache-ram 0 -fa on`). greedy여도 커널과 배치 경로가 바뀌면 로짓이 미세하게 달라지기 때문으로 본다. 원인 확정은 하지 않았다.
  - 12-11 이후 모든 비교(T, Tc, Tl, CPS, 프런티어 대비 RENAT 수치)는 같은 12-11 설정의 기준선(`base-D-r4`, 같은 날 r5·r6도 동일)과 짝을 지었다. 짝비교 결론은 유지된다.
  - **절대 수치를 날짜가 다른 실행끼리 비교하면 ±0.05 규모의 설정 효과가 섞인다.** 앞으로 보고서에 서버 인자와 llama.cpp 빌드를 함께 적는다.
- 독립 감사(`audit/independent-20261212`)의 재계산과도 맞다. S2 첫 답의 목표 일치율 .225는 무작위 재배정 기댓값 .224와 같고, T3 첫 답은 .111 대 .056이다. 이 숫자들은 "통과 수 증가 ≠ 지시 이해"라는 우리 정정과 일치한다.

## Correction (12-13 00:10): gap aggregation
- **The "+0.45 (95% CI 0.26–0.61)" reported above is wrong.** Recomputed from the original files with the same definition:
  - Files: `eval/claude-opus-D.json`, and same-day T1c+T `research/genesis/neural-2026-12-12/eval/4b-t1c-DT.json`, score 0.2709, the same as at the time.
  - Paired per-case mean difference: **+0.368**. Bootstrap with resampling by family (16 families): **[0.165, 0.552]**.
  - Mean of the per-family differences: +0.342 [0.144, 0.531].
- Most likely cause: the earlier figure was computed against T1c's D condition (no typed harness) rather than T1c+T. The calculation script was not kept, so this cannot be confirmed.
- The original text above is kept unchanged. The conclusion (the gap is driven by the neural model) holds, but the size is +0.37.
