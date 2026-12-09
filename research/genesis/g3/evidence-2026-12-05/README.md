# G3-pc 원본 증거 — 2026-12-04~05 (사용자 PC: i5-12400F, 16 GB DDR5 단일 채널, GTX 1660 SUPER 6 GB, 970 EVO Plus)

PC `C:\Users\User\AI-Work\renat-pc\results` 및 `renat-ai\var\pc`에서 2026-12-09 회수. 해석은 `../G3-pc-status-2026-12-05.md`.

- 001-probe: 장비 프로브. 120/140: 모델 다운로드와 sha256(공식 값 일치).
- 142/143: DiskSpd 순차·무작위 읽기. 144: Qwen4B llama-bench. 161/162/181–185: Bolt 74B llama-bench(-ncmoe 스윕, 162는 OOM).
- 171/201: 한국어 대화(Qwen4B no-think / Bolt no-think). 202 + bench-v2-bolt74b-nothink.json: Bolt Bench V2. bench-v2-qwen3.5-4b.json: Qwen4B Bench V2(thinking 켜짐).
- server-bolt74b-202-timings.log: Bolt 서버 요청별 prefill/decode 시간(Bench V2 36건 + 대화 1건).
- runner-2026-12-04..05.log: PC 작업 실행기 로그.
