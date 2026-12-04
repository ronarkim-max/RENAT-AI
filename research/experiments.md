# 실험 기록

| ID | 입력·실행 | 확인한 결과 | 한계/다음 |
| --- | --- | --- | --- |
| RI-001-A | 내부 합성 fixture, 디스크 저장 후 같은 프로세스 읽기 | 15개 통과, 기존 결과 S08 | 중단·별도 프로세스 시험 아님 |
| RI-001-B | 동일 fixture, Windows Node, 메모리 재실행 | 15개 통과, 모델 호출 0 | 실제 모델·호스트 미사용 |
| RI-002-A | 기존 지정 노트 네 개, Windows Node | 자체 시험 11개 통과, 두 읽기 결과 동일 | 고정 노트 읽기만, 모델 미사용 |
| BENCH-0 | `python -m renat.principles`, `python -m renat.bench` (2026-12-04) | 오라클 48/48 상태 재현, 528사례 분할 감사 통과(겹침 0) | 절차 생성 브리프, 사람 원문 없음 |
| RAI-R001-A | 소리·영상 A/B/C × 시드 3, 실제 렌더 12초 | A 측정 상관 −0.64~−0.72, B·C \|r\| ≤ 0.27, 합 불변량 A=1 | [RAI-R001](rai-r001-resource-dynamics.md). 사람 블라인드 미실행 |
| RAI-E001 | Qwen3-0.6B B0/B1 vs RENAT 0.1 LoRA, 잠금 96사례 | 의도 0.31/0.40/**0.84**, 전이 0.14/0.21/**0.58**, 전 항목 0/0/**0.24** | [RAI-E001](rai-e001-renat-0.1.md). 보류 원리 전이 0/24, 시드 1개 |
| CORE-0 | `tests/test_core.py`, `tests/test_mcp.py` (모델 없음, 스텁) | 7/7, 5/5 통과: 시뮬레이션 검증, 렌더, **별도 프로세스에서 대화·작품 복구**, HTTP·OpenAI 호환·MCP(공식 SDK) 왕복 | 실제 모델로는 접점 반복 시험 안 함 |
| EXPORT-0 | 병합 → llama.cpp 변환 q8_0 | GGUF 639MB 생성, PC로 옮긴 뒤 SHA-256 일치 | Ollama 실행은 미검증 |

원본 식별자는 [출처 목록](source-register.md) 참조. 다음 결과는 날짜, 커밋, 버전, 명령, 입력/출력 지문, 실측과 누락을 남긴다.
| UCR-0 | `tests/test_ucr.py` | 13/13, Table V1 `parseProject`(main·ui-r5) 수용 | Table 앱 화면 시험 아님 |
| UCE-002-A | `experiments/uce002_wind_machine.py` | 에너지 오차 8.5e-5, 해석해 대비 3.8e-4, 절제 시 효과 0, Table 왕복 편집 반영 | 준정상 공력·1자유도 |
| UCE-004-A | `experiments/uce004_ega_roundtrip.py` | Table 문서 편집 5종 왕복, 보호 구간 위반 편집 거부, 별도 프로세스 신호 동일 | JSON 수준 편집, 모델 제안 없음 |
| RAI-R001-B | 같은 실험을 UCR 실행기로 재실행 | 결론 동일(C 동일, A·B \|Δr\| ≤ 0.05) | 측정 영역 변경 |
