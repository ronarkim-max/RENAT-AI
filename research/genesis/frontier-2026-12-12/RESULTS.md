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
