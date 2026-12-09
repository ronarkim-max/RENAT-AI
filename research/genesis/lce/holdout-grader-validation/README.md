# LCE-001 숨김 검사기 검증용 참조 해법 — 학습·프롬프트·모델 입력 금지

`reference_solutions.py`는 개발 담당 Claude가 **직접 작성한 정답 코드**다. 목적은 `scripts/lce001_run.py`의 숨김 검사가 풀 수 있고 올바른지 확인하는 것뿐이다(2026-12-05: 5과제 모두 전 검사 통과).

- RENAT AI 합성 성공으로 집계하지 않는다. 학습 데이터·few-shot·프롬프트·검색 대상에 넣지 않는다.
- 실행: 저장소 루트에서 `python3 research/genesis/lce/holdout-grader-validation/reference_solutions.py` (OS 격리 필요, 라이브러리는 PyPI에서 wheel로 설치).
- 이 파일이 노출된 이상 `lce001-ai-holdout-v0`는 개발/진단 세트로만 쓰고, 독립 판정에는 새 holdout(v1)을 별도로 사전등록한다.
