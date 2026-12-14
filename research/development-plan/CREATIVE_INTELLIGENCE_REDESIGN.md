# 차세대 RENAT 창작 지능 — 연구 전략 전면 개편
2026-12-14 사용자 확정. ChatGPT–Gemini 상호 비판 및 Genesis 실험을 종합한 최신 실행 계획. 기존 목표·권리·승인·공통 계약·잠금 평가 및 연구 계보는 유지한다. 특정 아키텍처의 채택이나 성능 입증이 아니라 경쟁 가설의 검증을 승인한 문서다.

## 1. 최상위 목표와 전략 전환
예술 전 분야에서 동시대 프론티어를 **신경망 자체와 전체 시스템 각각** 초월하고, 실제 전문 작품과 변혁적 창의성을 실현한다. 극한 지능 압축, 독자 가중치·아키텍처·학습 계보, Frontier Continuity, Intelligence Continuity, Progressive Model Independence, ICP/VEP, 인간 창작 주권은 타협하지 않는다. 특정 작은 LLM/LoRA 반복 학습이나 typed harness 점수를 지능 자체의 발전으로 대체하는 방향은 폐기한다. 단, 이미 유효한 모델·학습 경로·실험은 보존하며 필요하면 활용한다.
연구 중심을 **창작 세계의 구조·감각·개념을 직접 처리하고 경험으로 발전하는 재귀적·신경기호적 지능**으로 이동한다. 기존 4계층과 Table 3-Primitive Core를 기반으로, 기존 구조보다 강한 외부 통합 구현·가중치·데이터·학습법을 적극 흡수한다. 재사용→개조→융합→내재화→압축→필요한 독자 연구. 덕지덕지 붙인 도구/모델 모음이나 영구 외부 LLM 지배 구조는 최종안이 아니다. 연구의 공격성·범위·깊이·속도를 근본적으로 확대하되 조사량 자체를 성과로 삼지 않는다.

## 2. 전환 근거와 현재 증거
기준 개발 브랜치 genesis/integration-01, 2026-12-14 확인 HEAD c6f5e61(실제 최신 HEAD는 작업 시 재확인). Table claude/v2-p0-03 기준 140cb48. 이전 기록은 수정·삭제하지 않는다.
- [기반 모델 결과](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/absorb-2026-12-13/RESULTS-MODELS.md): locked V2 T T1c 0.271→Gemma E4B 0.471, 유효 14→29/36, p=0.0003; D 0.241~0.263 vs 0.191은 유의하지 않음. 9B 증류 D +0.087(4B 교사 대비), 기존 최고 대비 확정적 개선 아님. 인과 구조 0.985는 12문항/약 4 독립 질문; 직접 오디오 0.315(우연 수준).
- 6GB에서 QLoRA 학습→GGUF→서빙 성공, GPU peak allocated 4373 MiB; CPU 임베딩 오프로딩·텍스트 전용 타워 제거, 약 55초/2k 토큰 문항. 전체 자원 압축 입증은 아님.
- WM-1 작품별 대리 모델/능동 탐색: 동일 렌더 예산 9/12 우위, 초기 작품별 177~180 렌더 필요. render_fast 7.5x(해당 경로). WM-2 일반화 GNN 및 b/c 실패·미확인. 기존 자산 보존.
- [WM-3b](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/world-2026-12-13/RESULTS-WM3b.md): WM-3 3/180 실패; WM-3b 16/180 vs Gemma Act 4/180 (p=0.0075), GNN 20/180. 765행 중 320 학습; 표현 4배 압축, 교사, 라벨, 기반 모델을 동시에 변경했으므로 각 효과의 인과 분리 필요. T 0.471→0.409 회귀 실패(허용 0.05). 학생만 11, 계획기만 15, 공통 5, 합집합 31/180은 oracle 상한이지 실제 시스템 성능 아님.
- Opus 비교 비잠금 60문항 5 vs 3 성공(p=0.69), 초월 미입증. 과거 0.639 D/T 표기 혼재는 원본 조건 대조 전 확정 격차로 사용 금지.
- INV-1 Faust+MAP-Elites 190/288 vs Faust random 159 vs 기본 128; 사전등록 기준 1.2x/1.5x 미달로 기각. 기존에 관측 안 된 70셀은 특징 공간 다양성이지 예술 품질이 아님. Faust fmath 최신 경로 연결 수정 후 INV-2 결과 대기.
- Table 다중 객체·강체/연체·광학·DSP·물리-음향 연결 및 Shards 720p/336 frames/64 spp/35분은 실행 환경의 성과. Claude 제작 작품을 RENAT 자율 창작으로 간주하지 않는다. 사용자 청취에서 음향 품질 부족 확인. 전문 작품 블라인드 평가와 감각·미학은 가장 큰 증거 공백.
- 진행 중 FUSION-1([사전등록](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fusion-2026-12-14/PREREG-FUSION1.md)), WM-3c, CAND-1(7개 GGUF 비교), MERGE-1, INV-2를 최신 기록에서 확인. 새 계획 때문에 재시작·취소·잠금 변경 금지.

## 3. 경쟁 아키텍처 — 연구 가설, 확정 설계 아님
작품 정본 G는 Table에 둔다. AI는 구조/위상/타입/시간·인과, 다중 감각 상태, 개념·철학·감정·의도, 가능한 행동, 불확실성, 기억·규칙을 필요한 정밀도와 표현으로 보존한다. 하나의 평탄 토큰열 또는 단일 벡터로 모든 정보를 강제 압축하지 않는다. 잠재 사고 S의 반복 갱신 F(S,G,관측,의도,경험)과 적응형 계산, 관측·실행·검증이 연결되는 방향을 경쟁시킨다. 후보:
- A: 현재 Gemma + typed Act + GNN/WM + 탐색, soft-token 융합. 기존 기준선, 강한 외부 모델의 교체 가능성 보존.
- B: graph-native 재귀 추론(NAR/TransNAR/CLRS, HRM/TRM/EBR, Deep Equilibrium, Stack GNN, Graph Transformer, 전역·계층·시간적 메시지). 작은 공유 가중치 반복 사용과 적응적 중단; 장거리 over-squashing, 수렴과 정답의 차이, 반복 비용을 확인. 초기 7~50M급은 후보일 뿐 고정 제약 아님. 직접 그래프/포트/시간 처리 vs Act 토큰 기준선.
- C: 구조·감각·개념의 계층별 교차 어텐션/latent 교환(TransNAR, C2C, LCM, Coconut, JEPA 등). LLM 간 KV 방식은 GNN/감각 인코더에 그대로 적용 가능한 사실이 아니다. soft tokens vs 중간층 cross attention vs 독립 구조의 대조. 양방향 공동 추론·공동 학습 및 지식 이전은 가설; 동결 모델도 출력 회귀 가능. 궁극적으로 철학·미학·문화·은유·초학제적 개념을 자체 계보에 내재화.
- D: VSA/초차원 표현, Active Inference, 비Transformer 계산, 에너지/확률적 추론, 새로운 통합 구현. 관계 기억과 능동 관측 등 실제 이점이 있는 부분만 채택. 보상 해킹 자동 해결 주장 금지. NCA/Lenia는 창작 기질 후보이지 범용 지능 입증 아님.
- B+C+아래 혼합 역설계/경험 학습이 유망한 출발점이지만 개별 기술 나열이나 고정 결합 명령이 아니다. 더 강한 선행 통합 구조가 있으면 우선 재사용하여 개발 단계를 건너뛴다.

## 4. 연구 포트폴리오 및 실행 순서
P0는 기존 제품 게이트를 바꾸는 번호가 아니라 현행 연구 우선순위. 동시에 모두 설치/학습하지 않고 기존 승인과 병목, 기회비용에 따라 저비용 탐색→반증→선별적 실제 흡수→확장한다.
1. **재귀 그래프 지능**: 기존 WM-2 실패를 진단하고, 실제 그래프·의도·시간 관측에서 유효한 행동을 내는 micro-model을 강한 non-recurrent/graph/heuristic 기준선과 동일 데이터·추론 예산에서 비교. 교사 성공률, 데이터 다양성, 토폴로지·시간 분포, OOD 규모, 재귀 깊이/수렴/정확도, CPU/RAM/VRAM/시간을 측정한다. 기존 20/180은 역사 기준선이며 새로운 독립 홀드아웃 및 더 강한 탐색 기준선도 필요. 단일 좁은 과제의 승리로 아키텍처 전체를 교체하지 않는다.
2. **혼합 이산·연속 역설계**: [Table 공동 계획](https://github.com/ronarkim-max/Renat-table-v2/blob/main/docs/CREATIVE_INTELLIGENCE_EXECUTION.md). 연속 파라미터는 ADAC/Faust JAX/faustax 등 기존 미분 가능 구현을 우선 조사·재사용하고, 이산 구조·법칙은 합성/진화/탐색, 불연속·접촉은 필요한 근사/검증 사용. 동일 Table 원본·실행 계약을 유지. 작은 서브그래프에서 gradient sanity/유한차분, 실제 Table과의 출력 일치, 동일 목표/전체 비용의 WM-1·random·gradient-free 기준 비교. 목표 달성, 초기화/compile 비용, backward 비용, 실패율을 포함한다. 1~5회 또는 10회 역전파로 해결된다는 보장 없음.
3. **잠재 융합**: FUSION-1 R/S/Z/N 사전등록 그대로 완료, 신규 180 홀드아웃이 primary. 동일 데이터·스텝·모델·총자원 및 진짜/교란/영/무정보 대조, 정보량과 회귀 측정. 실패가 GNN 무용성을 곧바로 증명하지 않음. TransNAR식 교차 어텐션, C2C식 이종 정렬 등 대안으로 원인 분리. 지식이 실제 판단을 개선하고 비용을 줄이는지 및 내재화 후 독립 성능을 검증.
4. **감각·미학**: 음악/음향 특화 인코더(MERT, CLAP 등), 영상·동역학(V-JEPA 등), 전문 품질 모델과 사람의 비평/수정 이력을 권리 확인 후 흡수. 고수준 개념·시간/스펙트럼/형상 정밀 정보 모두 보존. 기술적 무결성, 지각 품질, 창작 의도 정합성, 다양한 미학적 선호와 독창성은 별도 축; MOS/CLAP/압축 진보/novelty 점수만 최대화 금지. 사용자·전문가 블라인드 비교와 의도적 왜곡 반례, 전위 작품 포함. 비상업 자산은 허용된 독립 평가만.
5. **발명 및 경험 내재화**: SOAR/Hindsight, DreamCoder/LILO/Stitch, ASAL/OMNI-EPIC, OpenEvolve/ShinkaEvolve, NCA/Lenia, compression progress 등의 기존 결합 구현 흡수. 실제 세계에서 후보 규칙/프로그램→실행→새로운 감각/개념/인과 발견→검증→추상화→ABI 후보 및 신경망 학습→미지 작품 재사용. 원래 의도 달성 vs 우연히 발견한 새 표현을 분리. 새 코드·모듈의 검증/격리/승인과 원본 보호 유지. 실제 재사용 시 압축·전이·품질·비용 개선을 입증. 탐색 성공을 학생 정책에 내재화하고 다시 더 좋은 탐색 교사가 되는지 검증. 무제한 자기수정/새 에이전트 조직 금지.
6. **능력 보존과 독립 계보**: 기존 MERGE-1, task adapters 등 보존. 다중 과제/증류/지속 학습/잠재 정렬/공동 학습/구조 압축의 선행 구현을 비교. 편집이 개념과 작곡을 파괴하면 채택하지 않음. 동결·분리·병합은 임시 방법일 수 있으나 영구 라우팅을 최종 목표로 삼지 않음. 외부 교사가 공급한 능력과 자체 데이터/추론 발전을 구분. 6GB→24GB 가능 자원 증가에 맞춰 소형 독자 계보를 확장; 300M~1B는 검증 후보이지 충분하다고 단정하지 않음. 외부 기반 파생 모델과 독립 사전학습 모델의 구분 유지.

## 5. 외부 기술 탐색 지도
아래는 Gemini–ChatGPT 협의에서 발굴한 시작점이며 RENAT 통합/성능/권리 검증 완료 목록이 아니다. 원문·공식 저장소·가중치·데이터·리비전·라이선스·실측·실패·후속 연구와 이미 결합된 구현을 확인한다. 수십 개 기술 이름 수집을 넘어 탐색 깊이와 범위를 확대하되 모든 후보 설치 금지.
- 구조 추론: CLRS, Generalist Neural Algorithmic Learner, TransNAR, Deep Equilibrium Algorithmic Reasoning, Recursive Algorithmic Reasoning/gnn-call-stack, causal regularisation, TRM/HRM/EBR.
- 잠재 융합: [C2C](https://github.com/thu-nics/C2C), [Coconut](https://github.com/facebookresearch/coconut), [LCM](https://github.com/facebookresearch/large_concept_model), JEPA, multimodal alignment, cross-attention, adaptive compute.
- 경험·발명: [SOAR](https://github.com/flowersteam/SOAR), DreamCoder, [LILO](https://github.com/gabegrand/lilo), Stitch, [ASAL](https://github.com/SakanaAI/asal), OMNI-EPIC, OpenEvolve, ShinkaEvolve, DGM(격리 검증된 제한적 연구만).
- 역설계: [ADAC](https://github.com/cucuwritescode/adac), [faustax](https://github.com/DBraun/faustax), Faust JAX, DDSP, differentiable rendering/physics, hybrid discrete-continuous optimization.
- 감각: MERT, CLAP, V-JEPA, Audiobox Aesthetics, SongEval(권리 제한 명시), 비주류 예술/음향 데이터와 평가 모델.
- 대안: VSA/Hyperdimensional Computing, [pymdp](https://github.com/infer-actively/pymdp), Active Inference, NCA, Lenia, recurrent/SSM/energy-based models, 압축 진보·개방형 학습. 기술 목록 밖의 더 좋은 구조 적극 발굴.
기존 [지능 흡수 전략](INTELLIGENCE_ABSORPTION.md)의 모델 압축·증류·최적화 자산 및 [기술 포트폴리오](TECHNOLOGY_PORTFOLIO.md)도 계속 활용한다.

## 6. 평가 및 채택 원칙
별도 평가 관리 시스템을 만들지 않고 현행 prereg/locked/holdout/실험 기록에 적용한다. (a) 신경망 자체(외부 탐색·하네스·교사 도움 분리), (b) 전체 시스템(동일 Table/도구/관측/반복 예산 프론티어 비교 및 자유 예산 비교), (c) 실제 전문 작품(블라인드 다평가자·다양한 매체·콘셉트 정합·독창성·직접 편집), (d) 능력 보존·새로운 분야 및 법칙 OOD, (e) 전체 비용(CPU/GPU/RAM/VRAM·시간·데이터 생성/학습·추론·렌더·에너지 가능한 경우), (f) 발전 효율(새 경험당 지능 증가·재사용·망각)을 분리. 잠금 문항/정답 외부 전송 금지. 외부 비교는 적법한 비잠금 과제와 승인된 접근만. 반복 연구에 쓰인 문항을 새 primary로 사용하지 않음. 사전 기준 미달이면 실패로 기록. 성과 배율의 합산/곱셈 금지. 실제 우위가 없는 복잡한 조합은 축소한다.
프론티어 초월은 현재 미입증. 실제 작품을 Claude가 만들었는지 RENAT이 자율적으로 만들었는지 구분. 신경망·전체 시스템 각각 다수 독립 창작 과제/전문가 평가·자원 파레토를 통과해야 주장 가능. 장기적 독립 기반, 변혁적 창의성 및 지속 추격을 유지하되 성공 보장/기한 추정 금지.

## 7. 운영과 인계
현재 로컬 6GB GTX 1660 SUPER, RAM 16GB, Windows/WSL2와 승인된 CPU 환경을 기준으로 한다. 향후 24GB는 조건부 확장이지 구매/비용 승인 아님. 4B 미세조정에 자원 고정하지 말고 강한 외부 지능·경량 전문 모델·이미 통합된 연구 자산의 실제 흡수를 우선한다. 기존 실험을 다음 안전한 경계에서 이어서 진행, GPU 충돌 조율, 다른 작업 임의 종료 금지. 신규 다운로드·설치·유료 API·클라우드·외부 데이터 전송·main 구현 병합·권한 변경은 기존 승인 절차. 기존 잠금 평가·원본·실패·브랜치·인수인계 보존. Claude는 근거에 따라 방법을 자율 선택하고 실제 코드·실측·작품을 제출한다. 연구 방향의 변경이지 전체 재작성·새 관리 시스템 구축 지시가 아니다.
