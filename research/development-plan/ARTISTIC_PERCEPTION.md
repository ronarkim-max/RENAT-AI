# 예술 특화 독립 지각·추론 지능 — 2026-12-12

> **목표 중심 실행 원칙 (2026-12-12):** 이 문서의 기술 목록, 설계 후보, 세부 실험 및 순서는 참고용이다. 신규 연구의 실제 접근·순서·세부 구현·실험 선택은 현재 증거와 병목에 따라 실행자가 자율 결정한다. 더 우수한 공개 성과가 있으면 대체할 수 있다. 전부 설치·구현하거나 제안된 수치를 강제하지 않는다. 기존 확정 계약·P/G 게이트·잠금 평가·권리·안전·승인/예산은 유지한다. 목표 달성과 실측 증거를 우선한다.

## 결정 및 범위
GPT-6.3 Astra에서 드러난 능력을 연구 기준으로 삼되 Astra/API/SDK/서비스/출력 호출을 RENAT의 제품·런타임·학습 의존성으로 도입하지 않는다. 목표는 직접 보고 듣고 시간적·인과적·미학적 관계를 추론하며 스스로 관측·실험·수정·학습하는 독립 지능이다. 공개되고 이용 허용된 코드·가중치·데이터·알고리즘·학습 레시피 및 이미 결합된 구현을 최대 흡수→개조→융합→내재화하고 장기 독자 가중치/아키텍처, 예술 분야 프론티어 우위, 극한 경량화를 유지한다. 비공개 자산 추출, 약관 우회, 허용되지 않은 출력 증류 금지. Astra는 제품 의존성이나 학습 교사가 아니다.

## 증거 지도
확인 2026-12-12. [공식 발표](https://openai.com/index/introducing-gpt-6-3-astra/), [모델 가이드](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.3-astra), [영상 도구](https://developers.openai.com/api/docs/guides/tools-video-understanding), [시스템 카드](https://deploymentsafety.openai.com/gpt-6-3-astra/model-safety-and-behavior).
- 확인된 외부 동작: 전사 없이 오디오 직접 처리, 영상 내 소리와 움직임의 관계 추론, 필요 구간/프레임률을 선택하고 재관측, 긴 작업에서 여러 도구 호출을 이어가는 persistent reasoning, 공학·코딩·시각 디자인 개선. API 표면의 기능이며 내부 인코더/융합/학습 알고리즘 공개를 뜻하지 않는다. 음색·미학 전문 우위, 원시 모든 프레임 처리, 실제 하드웨어 제어 능력, 지속학습 가중치 변경은 확인된 사실이 아니다.
- 미공개: 정확한 인코더/융합 구조, 잠재 표현, 학습 데이터/레시피, 가중치, persistent 내부 상태 및 학습 정책. 아래 후보는 대응 기술이지 Astra 내부 기술로 단정하지 않는다.

| 후보 및 원문 | 흡수할 대상 / 증거와 한계 |
|---|---|
| [Native Active Perception / OmniAgent ICML 2026](https://proceedings.mlr.press/v306/xing26g.html), [코드](https://github.com/HarryHsing/OmniAgent), [논문](https://arxiv.org/abs/2606.19341) | Qwen2.5-Omni-7B 기반의 on-demand AV 관측·추론, 지속 텍스트 기억, SFT/RL 및 test-time scaling. 저자 보고 LVBench에서 72B 비교군을 73% 적은 프레임으로 능가. 음악 품질/Astra 직접 비교 아님. 텍스트 기억은 기준선이지 잠재 융합 달성 아님. |
| [Audio-Guided OmniAgent (별개 연구)](https://arxiv.org/abs/2512.23646), [코드](https://github.com/KD-TAO/OmniAgent) | 오디오 단서로 세부 영상 탐색·전문 도구 조율. 외부 API 의존 구현은 그대로 채택하지 말고 로컬 탐색 정책/알고리즘만 권리 확인 후 활용. |
| [WeMM-Video](https://github.com/Tencent/WeMM-Video), [보고서](https://arxiv.org/abs/2611.26409), [라이선스](https://github.com/Tencent/WeMM-Video/blob/main/LICENSE) | 2B/9B/35B 계열의 AV 통합·hybrid thinking; 작은 체크포인트 우선 검토. 각 체크포인트/코드/양자화/학습권리 개별 확인(일괄 Apache 단정 금지). 6GB 구동 미검증. |
| [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) | end-to-end 시청각 추론 및 혼합 음원 이해, 인코더/시간 정렬/융합 기준선. 30B급은 현 장비 자원 제약. |
| [Nemotron 3 Nano Omni](https://github.com/NVIDIA-NeMo/Nemotron/tree/main/docs/nemotron/omni3) | 30B-A3B hybrid Mamba-Transformer MoE, 멀티모달 SFT/RL 공개 레시피; 활성 3B는 총 메모리 3B 의미 아님. 레시피/구조/효율 흡수 우선. |
| [SONIC-O1-Agent](https://github.com/VectorInstitute/sonic-o1-agent), [아키텍처](https://vectorinstitute.github.io/sonic-o1-agent/architecture/) | 구간별 증거 재사용·탐색·검증, 텍스트 기반 추론. 기존 단일 코어에 필요한 패턴만 흡수; 다중 에이전트 조직/LangGraph 서버 강제 금지. |
| [MERT](https://github.com/yizhilll/MERT), [MuQ](https://github.com/tencent-ailab/MuQ), [PE Audio Video](https://huggingface.co/docs/transformers/en/model_doc/pe_audio_video) | 음악 표현/시청각 표현 정렬 후보. 이 회차 원문·권리·수치 심층 검증 미완료; 재확인 후 선택. 임베딩이 곧 창작 판단이나 호환 잠재 언어는 아님. |
| [Qwen3.8-Omni-Flash 후보](https://arxiv.org/abs/2609.25611), [SleuthVLM 후보](https://arxiv.org/abs/2611.06083) | 이전 조사 후보. 현재 원문/실제 통합·가중치 공개 및 수치 재확인 전 미검증 상태로 유지. |

[권리 경계](https://openai.com/policies/services-agreement/): 외부 서비스 약관 및 개별 데이터/모델 라이선스를 확인하고, 허용되는 공개 자산과 자체 합성·실행 경험을 사용한다. 라이선스/버전/해시/학습·재배포 가능 범위/출처를 manifest에 기록.

## 통합 설계 및 실행 순서
기존 Genesis Intelligence Core/Creative World/Experience & Evolution/Adaptive Compute 및 Table ABI를 확장한다. 새 플랫폼/에이전트 조직/정본/메모리 서버 금지.
1. P0/P1: 최신 로컬/원격 HEAD 및 FC/TC 진행 기록 먼저 확인. 기존 observe/compile/backends/experience/compute/table_link 계약 감사. 균일 관측+정밀 DSP/영상 특징/구조화 관측, 공개 소형 AV 모델, 능동 관측을 동일 자원에서 비교. 필요 범위·해상도·fps·audio window·channel·ROI 선택, 이벤트 기반 탐색·coarse-to-fine 재관측, 불확실성/증거 참조·캐시·stop budget. 짧은 사건/음색 변화 누락도 측정. Table 실제 통합 전 P1 안정화 유지. GTX 1660 SUPER 6GB 및 현재 RAM 실측, 무단 다운로드/설치/비용/학습 금지. 기존 승인 안에서만.
2. P2: 기존 FC-02 episode/step/action/observation/verification에 시청각 artifact handle, revision, 시간 범위, 관측 정책, 출처, 실제/예측, 신뢰도 및 비용을 연결. 기존 실험 사본에서 음색 역설계, 믹싱 문제, 시청각 표현 규칙 발명, 관측→수정→재렌더를 검증. TC-01 발명·LCE·ACS 연계. 음악 전문 특징(FFT/STFT, onset, loudness, pitch 등)과 신경 지각을 구별하고 결합 효과 실측. 정밀 수치는 도구 근거 사용. 직접 관측 없는 텍스트 추정은 분리.
3. P2/P3: 동일 학생·예산에서 구조화 특징/텍스트 관측 vs 학습된 projector/cross-attention/latent bottleneck 등 비교. 공개 가중치의 권리 확인과 모델/토크나이저/차원/시간축 정렬, 정보 손실·전이·회귀 확인 후 소형 어댑터/학습을 선택. FC-02 기존 자체 실행·실패→수정 데이터 및 replay 재사용. 허용 데이터만 학습, 잠금 V2/P1은 훈련/탐색에서 격리. 단순 인코더 나열이나 임베딩 공유는 신경망 융합 증거 아님.
4. 장시간 지능: 기존 실험/체크포인트/재개/예산/취소/검증 루프를 목표·가설·증거·반증·수정·종료 조건과 연결. 긴 시간 자체보다 동일 예산 내 품질/재현/독립 복구를 검증. 지속 추론과 가중치 지속학습 분리. 하드웨어/물리 공학은 시뮬레이션/센서/실측/인과 개입을 이용한 추론 연구, 실제 장치 안전 제한 및 사용자 승인 유지.
5. P3~P5: AQB/ACS 실제 작품 블라인드 평가, 독립 가족, 최신 프론티어 공개 평가/허용된 비교. 가중치 자체/하네스/전체 시스템/작품 품질/비용 효율 분리. 동일 VRAM·시간·토큰·품질로 비교, encoder+KV+decode+렌더까지 총 자원 측정. 개선 없는 후보 기각/롤백. 장기 잠재 추론·독자 인코더·자체 기반·압축은 실측 필요성에 따라 확대. 제품 단계 및 기존 P/G/VEP 우선순위 불변.

## 공동 계약과 완료 기준
Table은 World Graph & Revision/Typed Capability ABI/Execution Islands 정본·실행·관측·편집 책임. AI는 관측 선택/추론/발명/학습 책임. 공통 관측 요청은 revision/asset handle/timebase/range/ROI/fps 또는 audio sample range/rate/channel/feature type/budget; 반환은 실제 timestamp/해시/단위/샘플링·오차/누락/출처/상태/비용. 실제 버퍼는 binary/handles, typed compact return·delta·cache를 기존 Sculta 계열 설계에 흡수. 재현성/스테일·권한·pin/undo/취소·실시간 격리 검증. 상대 저장소 [공동 실행 계획 브랜치](https://github.com/ronarkim-max/Renat-table-v2/tree/docs/independent-perceptual-intelligence-2026-12-12)와 계약을 조율. 원시 자산 외부 전송 기본 금지.
완료 기준은 문서/근거/권리/작은 비교 실험/독립 실행 증거. 현재는 연구·계획 변경이며 설치·모델 채택·실험·학습·성능 입증이 아님.
