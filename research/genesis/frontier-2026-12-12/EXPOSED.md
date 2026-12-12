# 외부(프런티어 공급자)로 전송한 평가 세트 기록
| 날짜(KST) | 세트 | 공급자/경로 | 비고 |
|---|---|---|---|
| 2026-12-12 14:45 | 잠금 Bench V2 브리프 36개(조건 D 규칙 문구 포함) | Anthropic, `claude -p`(Claude 플랜, Opus 5.5) | 실행 중 |
| 2026-12-12 14:45 | (시도) 같은 세트 | OpenAI, `codex exec`(ChatGPT Plus, gpt-6.3-astra) | 사용자 Codex 설정의 로컬 MCP 서버 오류로 시작 전에 36건 모두 실패. 모델 호출 전에 끝났을 가능성이 높지만 확인하지 못했다. 결과 파일은 `*.INFRA-FAIL.json`으로 보존. `--ignore-user-config`로 고쳐 재실행을 대기 중이다. |
| 2026-12-12 15:29 | 잠금 Bench V2 브리프 36개(재실행, 유효) | Anthropic, `claude -p`(Opus 5.5) | 완료 |
| 2026-12-12 15:29–15:45 | 같은 세트(시도) | OpenAI, `codex exec` | 모델 미지원과 사용 한도로 실패. 모델 응답 없음 |
