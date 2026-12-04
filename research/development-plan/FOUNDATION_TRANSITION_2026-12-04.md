# RENAT AI 기반 모델 전환 및 독립화 — 2026-12-04

사용자 승인 방향이며 실험 통과·구매·배포 승인이 아니다. 기존 1–7단계 및 Creative World Intelligence는 유지하며 충돌하는 모델 선정·자원·학습 순서는 이 개정이 우선한다.

## 결정
주력 차세대 기반: NVIDIA Nemotron 3.5 Bolt 74B-A9B (Hybrid Mamba-Transformer MoE, 74B 전체/9B 활성). BF16 원본은 학습·구조 연구용, 공식 24GB 저비트 GGUF는 추론용. [공식 발표](https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/), [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16), [GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF), [NeMo 학습 레시피](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16). 선정 근거는 로컬 추론 목표, 시각 입력, 원본 가중치 및 공식 학습 경로. OpenMDW 1.1 원문 및 리비전별 파생·상업·배포·증류·고지 조건을 검증한다. 라이선스 통과 전 배포 금지. Qwen 27B/35B 및 기존 소형 모델은 저비용 실험·대조군. 대안은 Nemotron Super VL 120B, 권리 확인된 Qwen 대형 모델, GPT-OSS. Edge0/Strata/Latent MoE, Star Elastic, KTransformers-FT, Sparse Upcycling, OLMo는 연구 후보이며 필수 의존성 아님. 초대형 GLM/DeepSeek는 비용·실익 검증 전 보류.

## 기존 0.1 보존
renat-0.1 브랜치 270d5e8b945b813672a54fab88e53b93196fb9be의 Qwen3-0.6B LoRA, Creative Bench v0, UCR 렌더, core/API/CLI/MCP, 로그/실패·계보를 보존. 보고된 잠금 96사례 의도 0.84/전이 0.58, 미지 원리 0/24 및 데이터 권리 미결(D-005)을 숨기지 않는다. 해당 데이터/가중치는 권리 해소 전 재학습·배포 금지. Qwen 어댑터를 Nemotron에 직접 이전하거나 비호환 가중치를 병합하지 않는다. 기존 실험 결과를 변경하지 않는다.

## 실행 순서
1. git status/브랜치/작업 diff 및 체크포인트·데이터·로그 해시/저장 위치 기록. 진행 중 학습은 정상 종료 또는 안전한 체크포인트 후 전환. 기존 코어와 UCR/Creative IR·Table V2 계약, 복구 시험 유지. 중복 서비스 금지.
2. upstream commit, tokenizer/template, license, artifact hash/size, runtime commit 고정. 현재 장비에서 다운로드·로드를 강행하지 않는다. 기존 소형/모의 백엔드로 구조화 출력, UTF-8, 도구 호출, 오류, 교체/복구 검증. 모델 설정 분리.
3. 승인된 장비에서 공식 GGUF 및 BF16 별도 기준선. 텍스트/이미지/영상 입력과 런타임 호환성, prefill/decode, p50/p95 지연, VRAM/RAM/디스크/비용, 긴 문맥·구조화 생성 측정. 동일 과제·도구·예산으로 기존 Qwen 원본/0.1과 비교.
4. NeMo AutoModel 공식 BF16 LoRA 레시피 기준 20-step 스모크: 유한 loss, gradient/adapter 변화, base 동결, 저장·재개·롤백. 공식 GB300 검증과 3090 학습은 구분. KT-FT/QLoRA/offload는 정확한 hybrid architecture 지원 및 실측 후 채택. GGUF를 BF16 학습 원본으로 취급 금지. 실패 시 작은 모델에서 파이프라인만 검증하고 대형 학습은 승인된 임대로.
5. 사용자 브리프·자체 오라클·권리 확인 공개 자료·Table 실행/수정·실패/피드백으로 SFT/LoRA. DPO/RLVR/CPT/증류는 데이터 권리 및 병목 입증 후 선택. 고정 홀드아웃 학습 금지, 모델/검색/프롬프트/도구 효과 분리. 기존 사전등록 승격 기준 유지. 새 모델 ID/manifest/rollback으로 등록.
6. 독자 아키텍처: 작은 프로토타입으로 latent expert 차원·희소 라우팅·expert streaming·저비트·인코더/생성 헤드를 비교. 분야별 expert 고정은 가설. 입증된 기술만 내재화. 기존 UCR/렌더/솔버를 공통 실행 계층으로 사용. 초기 모델이 음향/3D/물리/센서 네이티브 생성까지 한다고 가정하지 않는다.
7. 장기 독립: 자체 초기화 모델에 권리 확보한 교사 신호/데이터로 사전학습·증류·회귀 검증. 파생 모델과 독립 기반을 구분. 외부 지능 완전 이전 및 대형 단일 GPU 사전학습 보장 금지. P5 승격은 자체 가중치·데이터·학습/추론 통제와 실측 증거로 판정.

## 평가 및 하드웨어
기존 Creative Bench, RAI-R001, UCE-001~005, RI-001, 잠금 승격 문턱 유지. 다음 평가 설계용 비중 제안: 초학제 창의성 25%, 다매체 통합 20%, 실제 실행 20%, 과학·기술 정확성 15%, 예술 판단 10%, 일반 지능 유지 10%; 기존 점수 소급 변경 금지. 권리·안전·물리 제약·복구는 hard gate. 미지 원리, 한국어, 도구 호출, 인간 블라인드 평가 필수.
현 PC GTX1660 SUPER 6GB/RAM16GB 및 Claude CPU 2코어/RAM 약7GB에서는 소형/모의 실험 우선. 차기 후보 3090 24GB/RAM128GB/NVMe2TB 이상(구매 미승인). BF16 원시 가중치 약148GB, 2bit 이론 하한18.5GB, 런타임/activation/optimizer 별도. CPU/RAM 대역폭, PCIe, 캐시, 동시 앱 부하 검증. llama.cpp GGUF 추론 및 NeMo AutoModel 학습 우선. 구매·임대·외부 API·자료 전송은 승인 경계 유지. 디스크 여유 확인.

## 불변 원칙 및 Claude 인수인계
ICP, Intelligence Continuity, Progressive Model Independence. Second Brain/Third Brain/LLM Wiki/AI Dreaming은 출처 기반 기억 및 검증 후보이며 자동 학습 허가가 아니다. 예술 전반, 음악·영상·2D·3D·빛·공간·센서·물리·기계·신규 매체, 초학제 전이, 역설계, 도구 발명, 인간 편집 및 원본 보존. Renat Table V2와 독립 실행이 코어를 공유한다. 회사 운영 시스템 추가 금지.
Claude는 main 최신 커밋과 현재 브랜치를 fetch하고 문서를 읽어 계획 갱신. 진행 중 변경과 체크포인트 보존 후 diff/충돌 검토하여 통합한다. 강제 reset/rebase/push 금지. 0.1을 역사적 기준선으로 남기고 Nemotron 미실행을 명시한다. 모델 독립화, 권리/평가 분리, 스모크, 다음 실험 계획까지 자율 진행. 장비/네트워크/승인 차단은 재현 명령과 함께 기록한다.
