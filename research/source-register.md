# 초기 자료 출처

기존 원본은 변경·삭제하지 않았다. 아래는 이번 초기 통합에서 확인한 범위다. 원본 이름/연구 ID로 로컬 볼트에서 찾을 수 있으며, 개인 자료·대화 원문·대용량 자산은 올리지 않는다.

| ID | 자료 | SHA-256 또는 확인 근거 |
| --- | --- | --- |
| S01 | RI-001 어댑터 교체와 재현 증거 | `12BD69EA6382F12CBB1E337647148EBD48B960FD68FC8E32D61827BDC254495F` |
| S02 | RI-001 상태 재현 Wiki | `AD052F1C24A2B1F47FD7D0A02D30C2DEF6E308F9B5AE06E277FF560BF384C3FB` |
| S03 | RI-001 검증 공백 Dreaming | `835DA5ED78447125AF1EC36BAA1444A5A49DE100BF29895E5340653D0A45C893` |
| S04 | RI-001 독립 복구 실험 Third Brain | `5B13C32CF18D7E5A28A9F74E784CE20919611A9A041D47703E2DFDAF478865DB` |
| S05 | RI-002 독립 지식 코어 | `2F2BAAA846913E67C89F783650A8645C7C4E07F8D53F63F5F68D9DDC9CDF2F76` |
| S06 | REN-36 통합 지식 인프라 사용법 | `91A9196F389C16BDAEE78589D871F0F638BC787A87BC5FA92FD0EFFF81A7D13B` |
| S07 | ri-knowledge-v0.cjs | `AFF0C7257150584716045843DDC6288539C1BF537EB4F0CA830DDFAAA3EF278D` |
| S08 | RI-001 저장 실행 결과 | `03404F62B8A326D245B69203A3B929D778E0DBB0097FC60BF773A143CEC5C8A7` |
| S09 | RI-001 합성 코드 원본 | `B541A5C527348DAA9F1FAA8E331AF74D765D0476B2C2A32CE67E955D5963BD79` |
| S10 | 2026-12-04 사용자 창작 방향과 연구 설계 | 기존 'AI 만들기 방법' 대화에서 창업자 지시와 후속 설계를 확인해 비전·원리 전이·UCR·평가 초안·RAI-R001에 반영 |

원본 내용 변경 시 해시를 알리지 않고 교체하지 않는다. 별도 버전/권리 확인 후 새 행을 추가한다. 저장소의 통합 문서는 원본 사본이 아니라 근거를 참조한 현행 정리본이다.

## Genesis G0 외부 자료 (2026-12-04 조회, 실측 아님)
| ID | 자료 | 확인 근거 |
| --- | --- | --- |
| S-G0-01 | NVIDIA Nemotron 3.5 Bolt 74B-A9B 24GB 기술 페이지 | https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/ |
| S-G0-02 | Nemotron 3.5 라이선스 OpenMDW-1.1 | https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/llm-info/ ; https://github.com/OpenMDW/openmdw |
| S-G0-03 | OpenMDW-1.1 OSI 심사 논의 | https://lists.opensource.org/pipermail/license-review_lists.opensource.org/2026-August/006214.html |
| S-G0-04 | Qwen3.8-27B Apache-2.0 공개 보도 | https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/ |
| S-G0-05 | Bolt llama.cpp/GGUF 실행 가이드 | https://unsloth.ai/docs/models/nemotron-3.5-bolt |
| S-G0-06 | Bolt 3090 llama.cpp 커뮤니티 보고 | https://forums.developer.nvidia.com/t/nemotron-3-5-bolt-24gb-gguf-go-code-generation-reliability-with-llama-cpp-and-aider/386682 |
| S-G0-07 | NeMo AutoModel Bolt E2B LoRA 레시피 | https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16.md |
| S-G0-08 | Language Models Need Sleep (Behrouz 외) | https://arxiv.org/abs/2606.03979 |
| S-G0-09 | Language Models Need Sleep (Lee 외, 별개 논문) | https://neurips.cc/virtual/2026/poster/154950 |

## Genesis G1-prep 외부 자료 (2026-12-04 조회, 실측 아님)
| ID | 자료 | 확인 근거 |
| --- | --- | --- |
| S-G1P-01 | Soft Thinking (Zhang 외, NeurIPS 2025) | https://arxiv.org/abs/2505.15778 |
| S-G1P-02 | LLMs are Single-threaded Reasoners / Stochastic Soft Thinking (Wu 외, ICLR 2026) | https://arxiv.org/abs/2508.03440 |
| S-G1P-03 | LRT — Latent Reasoning Tuning (ICLR 2026), 코드 github.com/MobiusDai/LRT (권리 미확인, 미사용) | https://iclr.cc/virtual/2026/poster/10010844 |
| S-G1P-04 | COCONUT (명세 등록) | https://arxiv.org/abs/2412.06769 |
| S-G1P-05 | 관련 후보: LT-Tuning, INTACT(동결 backbone 잠재 추론), LiteReason, Soft Latent Thinking | https://arxiv.org/abs/2602.10229 ; https://arxiv.org/abs/2610.19568 ; https://arxiv.org/abs/2512.02240 ; https://arxiv.org/abs/2608.31069 |

## Genesis G2-lowend 외부 자료 (2026-12-04 조회, 실측 아님)
| ID | 자료 | 확인 근거 |
| --- | --- | --- |
| S-G2-01 | GTX 16 시리즈 Turing·Tensor Core 없음, 1660 7B Q4_0 41.35 tok/s | https://bestllmfor.com/guide/llm-gtx-1650-1660/ |
| S-G2-02 | TU116 FP16 전용 코어(FP32 2배) | https://www.tomshardware.com/reviews/nvidia-geforce-gtx-1660-turing-tu116,6027.html |
| S-G2-03 | 1660 SUPER 사양(CC 7.5, 336GB/s) | https://llmrun.dev/gpu/gtx-1660-super |
| S-G2-04 | Qwen3.5 소형 모델(0.8–9B, Apache-2.0) 및 지수 | https://artificialanalysis.ai/articles/qwen3-5-small-models ; https://github.com/QwenLM/Qwen3.8 |
| S-G2-05 | llama.cpp MoE 전문가 CPU 오프로딩 | https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide |
| S-G2-06 | 1660 Ti 6GB에서 35B-A3B ~28 tok/s 보고 | https://pub.towardsai.net/a-gpu-poors-guide-to-local-llm-inference-in-2026-48d59cafd215 |
| S-G2-07 | Tate collection metadata (CC0) | https://github.com/tategallery/collection (commit a51d8af) |
| S-G2-08 | Renat Table V2 PR #3 UCE / Substrate 문서 | https://github.com/ronarkim-max/Renat-table-v2/pull/3 |
