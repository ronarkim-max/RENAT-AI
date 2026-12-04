# 하드웨어 및 계산 전략
현 PC 기록 GTX1660 SUPER 6GB/RAM16GB, Claude 클라우드 작업공간 보고 CPU2코어/RAM7GB. 현재 사양은 재측정. 작은 모델/모의 백엔드/CPU 계약 실험부터. RTX3090 24GB는 우선 검증 대상이지 구매 결정 아님. RAM32/64/128GB 및 NVMe, PCIe/메모리 채널별 실제 병목을 측정하고 최소 충분 사양 결정. 별도 로컬 AI PC와 개인 창작 PC를 분리하는 기존 방향 존중.

74B BF16 원시 약148GB, 2bit 이론 하한18.5GB(메타/활성/캐시 제외). 145B Q4 원시72.5GB. MoE 활성 파라미터는 전체 저장 요구량을 대체하지 않는다. 단일 GPU 추론은 단일 GPU 전체 학습을 의미하지 않는다. 공식 GGUF/llama.cpp 기준선과 NeMo/PEFT 등 공식 지원 학습 경로 우선. 정확한 모델과 버전에 맞춰 Strata/KTransformers/expert cache/streaming/MTP 등 비교. KT-FT의 Nemotron 호환성 미확인. 공식 GB300 학습 레시피를 3090 지원으로 간주 금지. 학습·추론·렌더 동시 부하 및 저장 여유 체크. 임대/구매/외부 API는 승인된 예산만. 대용량 파일 Git 밖, 권리/해시/불변 위치/복구 테스트 기록.
