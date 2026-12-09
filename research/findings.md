# 발견

- FND-001 · 합성 어댑터 형식 차이와 공통 연산을 분리하면 고정 입력에서 같은 출력을 얻었다. [실험](experiments.md)
- FND-003 · 16 GB RAM에서 22 GB MoE 모델(Bolt 74B-A9B IQ2_XXS)이 mmap으로 실사용 속도(서버 decode 중앙 6.25 tok/s)로 동작하며, expert를 6 GB GPU에 더 올릴수록 느려졌다. 속도는 지능 증거가 아니다. [G3-pc](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/lce-01/research/genesis/g3/G3-pc-status-2026-12-05.md)
- FND-002 · 네 지식 층에서 기록·요약·검토 후보·가설을 명시적으로 나누면 하나의 로컬 계약으로 제공할 수 있다. 이는 모델의 미학적 판단이나 장기 학습 검증이 아니다. [RI-002](ri-002-knowledge.md)
