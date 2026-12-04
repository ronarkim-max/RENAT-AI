# Genesis G2-lowend — GTX 1660 SUPER 6GB / RAM 16GB에서 실사용 가능한 RENAT (2026-12-04)

브랜치 `genesis/g2-lowend` (← `genesis/g1-prep`). G0·G1-prep 코드와 잠금 평가(V1, V2)는 바꾸지 않았다. V2 keyword 기준선 0.7804도 그대로 재현된다. 이 문서는 **실측(이 개발 환경) / 외부 자료 / 추정(실측 대기)**을 구분한다.

## 0. 이번 단계의 방향 전환
| 지시 | 결정 | 근거 |
|---|---|---|
| 저사양에서 최대 지능 | 사전학습 2–8B 모델(로컬 llama.cpp) + RENAT 실행·검증·수정 코어 | 자체 소형 트랜스포머는 V2에서 null과 구별되지 않음(G1-prep) |
| 규모만 키우지 말 것 | seq 계열 확장 중단, 연구 체크포인트로 보존 | 같은 방식의 확대는 근거 없음 |
| 독자 가중치 장기 전략 | 사람이 서명 큐레이션한 데이터 → 4B QLoRA 어댑터(renat-derived) → 이후 증류 | 1660S에서 가능한 유일한 학습 규모(추정 4.4GB) |
| Latent Reasoning 우선순위 낮춤 | 기록 보존, 이번 단계 실험 없음, 언어 경로 유지 | 지시 6 |

## 1. GTX 1660 SUPER 호환성 (외부 자료)
- TU116 = Turing, compute capability 7.5, **Tensor Core 없음**. 대신 FP16 전용 유닛이 있어 FP32의 2배 속도로 반정밀을 처리한다. 6GB GDDR6 336GB/s, INT8 dp4a 지원.
- 귀결:
  - llama.cpp CUDA(MMQ 정수 커널, 비-tensor FlashAttention 경로)는 사용 가능하다.
  - FlashAttention-2·tensor core GEMM이 필요한 엔진(vLLM 최적 경로 등)은 이점이 없다.
  - **BF16 미지원** → 학습은 FP16 + loss scaling.
- 공개 실측 참고: GTX 1660(6GB)에서 7B Q4_0 생성 41.35 tok/s(프롬프트 148.91 tok/s). 같은 계열 노트북 GPU(1660 Ti 6GB)에서 35B-A3B MoE를 `--n-cpu-moe`로 약 28 tok/s에 돌렸다는 보고가 있다(외부, 미검증).

## 2. Adaptive Compute 프로파일 `gtx1660s-6g` (구현, 수치는 추정)
`genesis.compute.plan_model` / `python -m genesis pc-plan`. 대역폭 모델은 위 41 tok/s 공개 측정으로 보정했다(GPU 효율 0.48). 실제 PC에서는 `scripts/pc/calibrate.py`가 llama-bench 실측과 추정치를 나란히 기록한다.

| 후보 | 양자화 | 파일 | 배치 | 추정 생성 tok/s | 라이선스 | 역할 |
|---|---|---|---|---|---|---|
| **Qwen3.5-4B** | Q4_K_M | 2.9GB | GPU 전부, 16K ctx | ~57 | Apache-2.0 | **기본** 대화·계획 |
| Qwen3.5-4B | Q6_K | 4.0GB | GPU 전부 | ~42 | Apache-2.0 | 품질 우선 |
| Qwen3.5-9B | IQ3_XXS | 3.8GB | GPU 전부 | ~44 | Apache-2.0 | 고품질 모드(3-bit 손실 측정 필요) |
| Qwen3.5-9B | Q4_K_M | 6.1GB | 81% GPU + CPU | ~12 | Apache-2.0 | 비교용 |
| Gemma 4 E4B | Q4_K_M | ~5.0GB | GPU 전부 | ~59 | Apache-2.0 | 이미지·오디오 입력 |
| Nemotron 3.5 Bolt E4B 4GB | 4-bit | ~4.1GB | GPU 전부 | ~72 | OpenMDW-1.1 | 지시 따르기 대안 |
| Qwen3-14B | IQ3_XXS / Q4_K_M | 5.8 / 9.2GB | 78% / 49% GPU | ~11 / ~4 | Apache-2.0 | 14B 연구 |
| Qwen3.6-35B-A3B | IQ2_XXS | 9.3GB | 전 층 GPU + 전문가 절반 CPU | **상한 ~51** (공개 보고 ~28 @Q4, 1660 Ti) | Apache-2.0 | 대형 MoE 연구 |
| Qwen3.6-35B-A3B | Q3_K_M | 17.6GB | — | RAM 16GB 초과 → 불가 | | |

- 소형 모델 순위 근거(외부): Artificial Analysis 지수에서 Qwen3.5 9B와 4B가 10B 미만 모델 중 각 크기 최고였다.
- 모델 이름·저장소·GGUF 제공 여부는 다운로드 직전에 공식 저장소에서 재확인하고, revision과 SHA-256을 고정한다(검색 결과에 비공식 "Qwen3.8-4B/9B" 재업로드가 많아 제외했다).

## 3. Technology Portfolio 재검토 (저사양 적용 판정)
| 기술 | 판정 | 1660S 적용 |
|---|---|---|
| 극저비트 양자화 (IQ2/IQ3) | **채택(선별)** | 9B는 IQ3_XXS로 GPU 전량 적재, 35B MoE는 IQ2_XXS. 품질 손실은 Bench V2 + 대화 평가로 측정 후 결정 |
| BitNet류 1.58-bit | 보류 | 전용 학습 모델만 해당, 후보 모델 품질 미확인 |
| Expert offload (`--n-cpu-moe`) | **채택** | MoE 연구의 핵심. 값은 llama-bench로 스윕(값을 늘려 오히려 빨라진 사례 보고됨) |
| Expert cache / SSD streaming (mmap) | 연구 | RAM 초과 모델만 의미. RAM 16GB에서는 `--no-mmap` 상주가 우선 |
| CPU/GPU dense 분할 (`-ngl N`) | 채택(14B 한정) | 4–11 tok/s 추정, 대화형 하한 |
| KV 캐시 q8_0 | 채택 | 4B 16K ctx를 VRAM 안에 유지 |
| Speculative / MTP | 연구 | VRAM 여유가 작다. 9B + 0.8B 초안은 공간이 부족할 수 있다. MTP 네이티브 헤드 지원 여부를 확인 |
| 커스텀 CUDA 커널 | 보류 | tensor core가 없어 새 커널 이득이 불확실하다. llama.cpp MMQ/dp4a가 이미 대상 |
| vLLM / ExLlama / KTransformers | 보류 | Turing·6GB에서 이점 근거 부족 |
| QLoRA (bitsandbytes NF4 + FP16) | **채택(4B 이하)** | 추정 VRAM: 4B 4.4GB, 2B 2.8GB, 9B 7.5GB(불가) |

## 4. 실제 사용 가능한 독립 실행 환경 — RENAT Studio (실측)
`python -m genesis studio --open`. 한 코어에서 모두 제공한다.
- 대화
- 창작 계획: plan_v2 편집기
- 실행·렌더: MP4/WAV/PNG/PLY
- 자기 분석: 매체 활동·주기·포화, 원리별 인과 민감도, 끊긴 원리
- 수정: 자동 수정 / 모델 수정 / 사람 편집 트랜잭션
- 기억: 검색·메모
- 평가: 동의 필수
- 모델 교체
- UCR 내보내기

LLM 없이도 동작하며, llama-server를 켜면 같은 화면에서 모델로 대화·계획·수정한다. 모든 계획은 같은 IR 게이트를 통과한다.
- 헤드리스 Chrome으로 화면을 확인했다: 계획 → 렌더 → 분석 → 평가 흐름에서 JS 오류 0건.
- 보안 테스트: 127.0.0.1 바인딩, 외부 Host 차단(DNS rebinding), 실행마다 발급하는 토큰 없는 POST 차단, 경로 이탈 차단, 오래된 revision 편집 거부, 동의 없는 평가 거부, 원격 모델은 `--allow-remote` 필요.
- 오프라인 계획자 `studio_planner`(키워드 + 원리별 고유 매체 + 자기 수정)는 V2에서 0.811을 기록했다. 다만 V2 brief를 본 저자가 만들었으므로 **오염된 점수**이고, 실사용 편의 지표일 뿐 지능 근거가 아니다.

## 5. 자기 분석·수정 실험 H-G2-01 (실측)
채점 속성을 보지 않는 자기 분석만으로 수정했을 때 V2 점수가 바뀌는지 측정했다.

| 계획자 | 수정 전 | 수정 후 | 차이 95% CI (가족 클러스터) | 개선/악화 사례 |
|---|---|---|---|---|
| null | 0.298 | 0.298 | 0 | 0/0 |
| seq-0001 | 0.327 | 0.330 | +0.003 [0, 0.009] | 1/0 |
| keyword(오염) | 0.780 | 0.800 | +0.015 [0, 0.043] | 5/0 |

- 해석: 악화는 0건이지만 개선은 작고 하한이 0이라 **유의한 개선은 아니다**. 주된 효과는 끊긴 원리를 매체에 다시 연결하는 구조 수정이었다.
- 진짜 병목은 수정이 아니라 계획 단계의 원리 선택·이해다. 이는 사전학습 LLM 연결(G1/PC)로 풀어야 할 부분이다.

## 6. RENAT Creative Corpus — 실제 데이터 (실측)
- **Tate 컬렉션 메타데이터 CC0**(GitHub tategallery/collection@a51d8af). 69,201점 중 시간·빛·소리·키네틱·디지털 작품 781점을 추출해 학습 가능 권리로 등록했다. 이미지는 CC0가 아니라 제외했다.
- MoMA 데이터도 CC0지만 Git LFS라 이 환경에서 받지 못했다. PC에서 `git lfs pull`로 받을 수 있다.
- 실측 사실: Tate 시간 기반 작품의 매체 조합은 image+sound 229건, image+light 10건, light+sound 8건, light+space 5건이다. 빛·소리·공간을 원리로 묶는 RENAT 조합은 소장품에서 **드문 영역**이다(새로움 사전확률의 근거 후보).
- 데이터 엔진: 실제 작품의 매체 구성 × 원리 라이브러리 → 계획 → 실행 → 자기 분석·수정 → 검증된 창작 80건(평균 자기 품질 0.981)과 계획 파일.
  - 모두 `model_output`이며, **서명된 사람 큐레이션 없이는 학습 내보내기가 거부된다**(테스트 확인).
  - 학습 내보내기 형식은 QLoRA용 chat JSONL이며, 잠금 V2와의 누출 검사를 포함한다.
- 누출 가드 실제 작동: 처음 쓴 원리 설명 문구가 잠금 V2 brief와 4-gram으로 겹쳐 생성 전에 차단됐다. 문구를 다시 쓰고 재검증했다(F-G2-01).
- 스냅샷: `data/corpus-g2/`(해시 체인 875 레코드, 권리 표는 DATA_LICENSE.md).
- 미실행: 인간 평가(키트·Studio 평가 UI는 준비됨), 학술 원문 확보(차단된 네트워크 + 권리).

## 7. Table V2 공통 작품·실행·편집 계약 — UCR 0.1 (구현)
[UCR 계약 제안](UCR-contract.md) · `contracts/ucr-0.1/*.schema.json` · `genesis.ucr`.
- Table PR #3의 UCE 요구사항을 반영했다: 안정 ID, 단위·범위·시간축, 시드·버전 잠금, 타입 포트, 모듈 계약, 편집 트랜잭션, 관측/예측/추정 분리, 공유 capability 기술자.
- 검증 결과:
  - Genesis IR ↔ UCR 왕복 해시 동일
  - Table 전용 필드는 extensions로 보존
  - Table의 파라미터 편집이 IR에 반영
  - 보호 구간과 오래된 revision 거부
  - JSON Schema 검증
- Table 저장소는 수정하지 않았다(문서뿐인 저장소이며 쓰기 권한도 없다).

## 8. 보안 공백 보완 (실측)
- **데이터 큐레이션 = 서명 승인**: 같은 Ed25519 체계를 재사용하고 `action=curate`로 레코드 해시·결정·메모 해시·nonce·만료에 묶었다. 다른 레코드, 바뀐 메모, 재사용, reject 서명의 승인 전용 시도는 모두 거부된다.
- **신뢰 루트 보호**: 저장소·/tmp 안, 그룹·전체 쓰기 가능, 소유자 불일치, 사람이 설정한 SHA-256 핀(`RENAT_TRUST_ROOT_SHA256`) 불일치·부재 중 하나라도 해당하면 거부한다. 핀을 설정한 뒤 승인자를 바꾸는 변조도 탐지한다. 샌드박스는 신뢰 루트 폴더를 숨긴다.
- 남은 위험: 같은 커널 격리, seccomp 없음. 핀 값 자체를 사람이 안전하게 보관해야 한다.

## 9. 실행할 수 없었던 하드웨어 실험 (조건과 명령)
[PC 런북](PC-runbook.md)에 모든 명령이 있다. 요약:
1. 모델 다운로드(승인 필요, 2.9–9.3GB) → SHA-256 기록.
2. `llama-bench` 보정 → `scripts/pc/calibrate.py` 기록(추정 대비 실측 비율).
3. Studio + 로컬 LLM으로 V2 실행: `python -m genesis bench --planner openai --url http://127.0.0.1:8080/v1`. 모델별 V2 점수, 유효율, tok/s, VRAM을 기록한다.
4. 35B-A3B IQ2_XXS `--n-cpu-moe` 스윕, 14B IQ3/Q4 `-ngl` 스윕.
5. 서명 큐레이션 → `export_training_jsonl` → `scripts/pc/qlora_train.py --dry-run` → 실제 QLoRA(4B) → 잠금 V2 비교 → 후보 등록(승격은 서명).

## 10. 재현 (이 환경)
```bash
python3 -m unittest discover -s tests                      # 54 tests
python3 -m genesis pc-plan [--model qwen3.5-4b --quant Q4_K_M]
python3 scripts/selfrevise_experiment.py var/g2/seq-plans.json
python3 scripts/build_corpus.py <tate artwork_data.csv> a51d8afc… var/g2/corpus 80
python3 -m genesis studio --open
```
비용 0원, 외부 전송 0건, 모델 다운로드 0건. 공개 CC0 메타데이터 CSV 24MB를 GitHub에서 받았다.

## 11. 다음 (PC 실측 후)
1. Qwen3.5-4B Q4 vs 9B IQ3 vs Bolt E4B로 V2·대화·한국어를 실측한다. 기본 모델은 이 결과로 정한다.
2. 사람이 Studio에서 작품을 평가하고 서명 큐레이션 20–50건을 만든 뒤 첫 renat-derived QLoRA를 학습한다.
3. Bench V2.1 계획: 위 F-G2-02(잠금 컴파일러의 법칙 입력 미연결 검사)를 반영하고 원리 가족을 확장한다. V2는 유지한다.
