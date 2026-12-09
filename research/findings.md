# 발견

- FND-001 · 합성 어댑터 형식 차이와 공통 연산을 분리하면 고정 입력에서 같은 출력을 얻었다. [실험](experiments.md)
- FND-004 · Bench V2에서 Qwen4B의 무효 계획은 JSON 형식이 아니라 IR 의미 오류다. 일반 규칙 두 문장으로 유효율이 2.8%→22% 올랐고, 실행 피드백 수리는 비용 대비 이득이 작았다. 제약 출력이 없으면 0점이다. [기록](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/g3/bench-v2-conditions-2026-12-09)
- FND-005 · 모델이 쓴 자체 시험은 틀린 구현(로렌츠 방정식 오류)도 통과시켰다. "creative-ready"는 정답 증거가 아니며, 독립 숨김 검사가 필요하다.
- FND-003 · 16 GB RAM에서 22 GB MoE 모델(Bolt 74B-A9B IQ2_XXS)이 mmap으로 실사용 속도(서버 decode 중앙 6.25 tok/s)로 동작하며, expert를 6 GB GPU에 더 올릴수록 느려졌다. 속도는 지능 증거가 아니다. [G3-pc](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/lce-01/research/genesis/g3/G3-pc-status-2026-12-05.md)
- FND-002 · 네 지식 층에서 기록·요약·검토 후보·가설을 명시적으로 나누면 하나의 로컬 계약으로 제공할 수 있다. 이는 모델의 미학적 판단이나 장기 학습 검증이 아니다. [RI-002](ri-002-knowledge.md)
