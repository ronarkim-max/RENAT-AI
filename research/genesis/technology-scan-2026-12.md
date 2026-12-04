# 기술·모델 후보 현행 확인 (2026-12-04 웹 조사)

아래는 **외부 자료 기록**이며 RENAT 실측이 아니다. 수치·지원 여부는 실행 전에 공식 저장소의 정확한 revision으로 재확인한다.

## G1 모델 후보
| 후보 | 확인 내용 (출처) | 권리 메모 | Genesis 판단 |
|---|---|---|---|
| Nemotron 3.5 Bolt 74B-A9B | 2026-10-15 공개, 하이브리드 Mamba-Transformer MoE, 74B/활성 9B, 24GB 목표의 네이티브 2-bit 배포본, 텍스트·이미지·영상 입력. HF ID `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`, `-24GB` 및 GGUF. Super VL 120B-A12B에서 압축 (NVIDIA research 페이지, llmreference, HPCwire) | OpenMDW-1.1 (NVIDIA LLM info). OSI 심사 중 소송 시 라이선스 종료 범위에 대한 비판 존재(OSI license-review 메일링, LWN) | 1순위 후보 유지. 3090 RTX 24GB + llama.cpp IQ2_XXS 구성의 커뮤니티 보고 있음(NVIDIA 포럼). 24GB 수치는 텍스트 전용 기준이라는 보도 → 비전 포함 시 추가 메모리 실측 필요 |
| Qwen3.8-27B | 2026-08 공개, dense VL, Gated DeltaNet 혼합으로 KV 캐시 부담 감소, 262K 컨텍스트, 4-bit 약 17GB 보도 (eWeek, NYU Shanghai RITS) | Apache-2.0 (27B). 대형 2.4T 모델은 별도 Max 라이선스 | 대조군 1순위. HF 검색 결과 다수가 **비공식 재업로드**이므로 공식 `Qwen/` 조직 저장소만 사용 |
| Nemotron 3.5 Lightning 30B-A3B | 2026-08 공개, OpenMDW-1.1, llama.cpp GGUF 존재 | OpenMDW-1.1 | 소형·고속 대조 후보(선택) |
| Nemotron 3.5 Bolt E4B / E2B | 소형 Bolt 계열. NeMo AutoModel에 E2B LoRA/전체 미세조정 레시피 문서 존재 | 확인 필요 | **학습 경로 스모크의 저비용 후보** — Bolt 계열 학습 도구 호환을 작은 모델로 먼저 검증 |

## 런타임·학습
- llama.cpp: Nemotron 3.5 Super VL/Bolt 지원 추가(2026-10-15 보도). Unsloth가 Bolt GGUF(IQ2_XXS + mmproj)와 llama.cpp 실행 가이드 제공, 기본 MTP 계열 드래프트 모델 사용 언급 → **기본 추론 경로 = 공식/llama.cpp GGUF**, speculative는 실측 후.
- NeMo AutoModel: Qwen3.8-27B 미세조정, Nemotron 3.5 Super VL LoRA·CPT 문서 확인. **Bolt 74B 학습 레시피는 이번 조사에서 확인 못함** → 74B 학습 가능성은 G1 미결 항목(HARDWARE.md "KT-FT 호환 미확인"과 동일 상태).

## 자기 발전 연구
- "Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories" (arXiv 2606.03979, CC BY 4.0, Behrouz·Hashemi·Mirrokni): Knowledge Seeding(작은 자기→큰 네트워크 증류) + Dreaming(RL로 합성 커리큘럼). Google Research 블로그 존재. 동명의 다른 논문(Lee 외, NeurIPS/ICML 2026: 컨텍스트를 빠른 가중치로 전환 후 KV 캐시 비우기)도 있어 **두 논문을 구분**해 등록.
- Genesis 적용: Experience 레지스트리의 dream 레코드는 이미 학습 자동 편입 금지. Sleep식 합성 커리큘럼은 G4에서 "합성 데이터는 검증기 통과 + 권리 확인 후에만" 규칙으로 격리 실험.

## Add / Replace / Fuse / Internalize / Simplify 판정 (G0 시점)
| 판정 | 대상 | 근거 |
|---|---|---|
| Simplify | PyTorch 의존 없이 numpy 학습 경로 | G0 목적(계약·재현·롤백 증명)에 충분, 설치 차단 우회, 의존성 1개 |
| Fuse | 네 지식층 → 하나의 Experience 레지스트리 | 검색·학습 manifest·실험 기록이 같은 레코드에서 파생 |
| Add (후보) | Bolt E2B/E4B를 학습 스모크 대리 모델로 | 74B 학습 경로 위험을 저비용으로 조기 검증 |
| 보류 | KTransformers/expert cache/저비트 커스텀 커널 | 실제 병목 측정 전 도입 금지(GENESIS 4계층 원칙) |
