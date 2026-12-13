# 의사결정

## 2026-12-06 최종 검토 반영
2026-12-06 최종 외부 검토 반영. 기존 Genesis, Clean Start, 독립화 목표, 권리·승인·잠금 평가 및 역사 기록 유지. 아래 현행 정책은 이전 일정/시간 목표/고정 장비 해석과 충돌할 경우 우선한다. 문서 반영이지 구현/학습/실측 완료가 아니다.
[공동 Table 결정](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/DECISIONS.md) 적용. VEP, 3-core, Override 6종/충돌 대기, 재현성 3종, P0~P5, LCE A/B 우선·C/D 제한, ACS 네 탐색 및 창작 문법, 저자원 특화 프론티어급 연구 가설과 단계적 하드웨어, 검증된 좁은 궤적 증류/SFT→조건부 RLVR→적응 추론·경량화 비교. 고비용 잠재/구조/대규모 학습은 증거와 자원 확보 후, 저비용 독립 연구 유지. 기존 Nemotron 74B 초기 확정은 역사 기록이며 G1 검증 조건부 후보. 이전 시간 목표는 역사적 가설. 고정 장비·고정 배분 정책 없음. 문서 변경만; 설치/학습/외부 전송/구매/비용에 대한 신규 승인 아님.

---


> **2026-12-04 이전 결정 (역사, G1 조건부로 개정):** D-FOUNDATION-2026-12-04: 사용자 승인 차세대 기반 Nemotron 3.5 Bolt 74B-A9B. 기존 Qwen 0.1 선택과 실측은 역사적으로 유효. 대안·권리·재검토 조건은 통합 명세 참조. [통합 전환 명세](development-plan/FOUNDATION_TRANSITION_2026-12-04.md).


- D-001 · 2026-12-04 · RENAT AI 비공개 GitHub 저장소를 단일 원본으로 선택. Obsidian은 같은 작업 사본을 읽는다. 수동 복사/자동 동기화 서비스는 채택하지 않는다. 여러 기기의 편집 충돌이 실제 반복되면 재검토.
- D-002 · 2026-12-04 · 독자 가중치의 창작 AI가 목표. 외부 모델 다운로드만으로 완료 아님. 실제 능력과 권리가 검증될 때만 다음 모델 계보로 진행.
- D-003 · 2026-12-04 · 운영 조직과 에이전트 관리는 범위 밖. 가중치/데이터·원본은 분리, 검증 근거와 텍스트만 저장소에 축적.


## D-GENESIS-2026-12-04 — 전면 개편
사용자 승인: 이전 개발 계획 중단, 4개 통합 계층 및 G0~G6 게이트로 대체. 이전 기록 유지. Nemotron 74B는 첫 주력 후보이며 G1 실측/권리/학습 가능성에 의해 확정 또는 교체. 기존 0.1/CWI 결과 보존, 실제 실행 담당자는 작업 중단 및 체크포인트 확인 필요. [현행 헌장](../GENESIS.md).


## D-GENESIS-CLEAN-START-2026-12-04
**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.

## D-LATENT-REASONING-2026-12-04
사용자는 언어를 거치지 않는 사고에 관심을 표명하고 성능 저하 및 구현 난이도를 우려했으며, 하이브리드 잠재 추론 연구 후보의 기록을 승인했다. 기존 언어 추론을 보존하고 Soft Thinking/LRT 우선 소형 실험, COCONUT/Huginn 비교, 멀티모달 잠재 표현 장기 탐색. 실제 품질·효율 검증 없이 기본 추론 변경 금지. Absolute Zero/POET는 보조 참고. [상세 연구](development-plan/LATENT_REASONING.md).


## D-PC-EXECUTION-2026-12-04
G2-lowend 후 사용자 승인: 로컬 모델 무료 다운로드·필요 의존성 설치·실행·평가·권리 확인 데이터 학습 실험. 유료 자원/외부 전송/인간 서명 대행은 제외. [실행 승인 범위](genesis/PC-APPROVAL.md).

## D-LCE-2026-12-05 — 사용자 승인
RENAT AI와 Renat Table V2를 Live Creative Extensibility 방향으로 통합 설계. 단일 AI 중심 판단·연구·코드 합성·학습, Table 공통 실행·직접 편집·자동 UI, 기존 ABI/IR/UCR 재사용, 외부 원리 선택적 흡수. 일반 통합 5–10분 및 복잡 초기 60분 목표(미실측), 미지 분야 독립 평가. [AI 상세](../CAPABILITY_SYNTHESIS.md) · [공통 계약](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md). 기존 Clean Start·모델 후보·독립 가중치·권리·예산 경계 및 역사 보존. 실제 설치/코드 변경/훈련 완료가 아님.

## D-V2-NATIVE-2026-12-05 — 사용자 확정
[Table 결정 V2-NATIVE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/DECISIONS.md#v2-native-01--2026-12-05--사용자-확정)과 [공통 LCE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md)을 적용한다. RENAT AI는 개방형 진화·역설계·능력 합성, Table은 독자 실행·직접 편집·관측과 가역 적용을 맡는다. 인공생명·뇌 시뮬레이션은 사례 연구로 보존한다. UCE/ICP의 기록을 참조하고 독립 검증 및 외부 도입 승인 조건을 충족해야 한다. Clean Start 및 모델 계보는 기존 기준을 따른다.

## D-TC-DOCS-2026-12-09 — 사용자 승인
TC-01의 변혁적 창의성·독자 발견 학습·프론티어 작품 우위 검증을 기존 Genesis/FC/AQB에 통합한다. 연구 후보·상세 실행 명세는 필요한 때 읽고, AGENTS는 안정적인 원칙, NEXT는 변경 가능한 작업 브리프, README는 탐색 지도에 집중한다. 목표·완료 기준·승인/검증 조건은 엄격히 유지하되 기술 선택을 위임한다. 경로/역사/잠금 평가/기존 권리/승인 범위는 보존한다. [TC-01](development-plan/TRANSFORMATIONAL_CREATIVITY.md). 문서 정리 이전 정본 커밋 e08a5e50da8b3478fd81c37d962355165356e6c8; 기존 AGENTS 전문도 이 커밋에서 확인 가능. 코드·학습·실험 완료 또는 추가 비용 승인 아님.

## D-HANDOFF-2026-12-09 — 인수인계 정리 (사용자 지시)
GPT(Paseo) 총괄·Claude Code 개발 체제 전환을 위해 [HANDOFF.md](../HANDOFF.md)를 추가했다. 코드는 main에 병합하지 않고 브랜치에 둔다(`genesis/lce-01` 7ecfbeb, `claude/lce-01-draft2` 8782362). 다음 개발은 두 브랜치 통합과 Table `v2-runtime-02` 계약 사본 정렬부터 한다. holdout v0는 참조 해법이 저장소에 있으므로 개발/진단용으로 강등하고, 독립 판정은 새 holdout v1로 한다.

## D-T1-TRAINING-2026-12-10 — PC 학습 경로 승인과 방법 선택
- **사용자 승인 (09:23 KST, 원문 요지):** 1(a)~(e) 전부 승인했다. 내용은 rft 명령, 학습 venv, 허용 스크립트 3개, Qwen3.5-4B 원본 체크포인트, 작업 중 절전 방지이고, 절전 방지는 작업이 끝나면 원래대로 되돌린다. nvidia-cublas도 승인했지만 Edge0은 핵심 지능 연구를 방해하지 않는 범위에서만 한다. 관리자 권한·보안 정책·유료 자원은 계속 별도 승인 대상이다. 학습 전후의 실제 지능 향상을 독립 평가로 검증하고, 오염·과적합·망각을 막는다.
- **방법 선택 근거:**
  - 학생이 자기 표본을 만들고 실행 오라클로 거르는 RFT/expert iteration을 쓴다. RLVR의 가장 싼 형태다.
  - 표본은 빠른 GGUF 런타임(65 tok/s)으로 만들고, torch는 학습에만 쓴다. 6 GB에서 GRPO처럼 학습 중에 생성하는 방식은 생성이 병목이라 택하지 않았다.
  - Qwen3.5는 transformers v5가 필요하다. Unsloth 문서는 Qwen3.5의 4-bit QLoRA를 권장하지 않고(양자화 차이), 4B bf16 LoRA에는 약 10 GB를 적는다. 1660S(6 GB, bf16 없음)에서 가능한 선택은 4B NF4 QLoRA 아니면 더 작은 모델이다. 학생을 기준선과 같은 4B로 유지하려고 4B QLoRA를 먼저 소규모로 검증하고, 불안정하면 fp32 연산 또는 2B로 내려간다.
  - 손실은 assistant 토큰에만 걸고, logits도 그 위치만 계산한다(어휘 248k).
- 사전등록: `research/genesis/fc/t1-2026-12-10/PREREGISTRATION.md` (genesis/integration-01, abc92f6).

## D-DIRECTION-2026-12-11 — 사용자 12-10 23:03 지시 반영
1. **평가 분리:** 모든 평가에서 유효율과 유효 시 품질(구성요소별)을 따로 보고한다(`scripts/split_metrics.py`, rft-eval이 구성요소 기록). T1b 재분석 결과, 향상은 유효율에서만 나왔고 품질은 같았다(사용자 가설 확인).
2. **독립 평가 보존:** 잠금 V2와 보류 개발 세트는 이제 "개발 신호"로만 쓴다. 최종 승격에는 **봉인 P1**(24사례, 저장소 밖 보관, 해시만 공개, 1회 개봉)을 쓴다. P1 조합은 해시로 모든 데이터 생성에서 제외한다.
3. **학습 방법 선택:** 데이터를 더 많이 넣는 SFT를 반복하지 않는다. 품질 신호를 직접 학습한다. **의도 우선 탐색 쌍 + ORPO**(참조 모델이 없어 6 GB에 맞음)로, 검증된 탐색 결과를 가중치로 증류한다. 온라인 RL(GRPO)은 이 하드웨어의 생성 속도로는 비실용적이라 보류한다.
4. **TC-01:** 재조합(QD 구조 변이) 다음 단계로 **새 법칙 발명**(식 문법 프로그램 탐색 → 살아 있음·조종성·통과 신호 아님·새로움 검증 → LCE 모듈)을 시작했다. 내재화는 DreamCoder식 sleep 단계로 한다: (행동 → 법칙) 학습, 모델이 제안한 법칙을 같은 오라클로 검증해 라이브러리에 넣는다.
5. **고품질 생성과 평가는 Table V2 엔진으로:** AI 쪽 `genesis/world.py`의 매체 실행기는 장난감 수준이다(흑백 입자, 단순 합성음). 이것을 키우지 않는다.
   - Table V2에는 네이티브 DSP(PolyBLEP 오실레이터, RBJ biquad, 딜레이, ADSR, 셰이퍼), python worker(LCE 모듈), sweep_tube 메시, 실시간=배치 동등성, 격리가 있다.
   - 다음 통합: **Genesis 계획 → Table 작품 문서 ops**로 옮긴다. 법칙은 LCE 모듈(`modules.law_manifest`)로, 매체는 Table 네이티브 체인으로 매핑한다. 렌더는 Table이 배치로 하고, RENAT은 관측만 받는다.
   - 책임 경계: Table은 실행·렌더·편집·승인, RENAT AI는 생성·탐색·학습·평가 판단.
6. **Rust·Edge0:** Rust 이관은 지능 실험이 GPU를 쓰는 동안 CPU 쪽에서만 진행하고, Edge0은 후순위로 둔다(변경 없음).

## D-DIRECTION-2026-12-11b (사용자 19:42 지시)
- 현재 방향 유지. T3 학습과 반복 평가를 완료하고 분석한다.
- TC-01 계층 라이브러리 학습을 발전시킨다. 탐색 효율을 넘어 **표현 공간과 생성 문법 자체의 확장**을 연구하고, 구조 지식의 포화·중복·과적합을 검증한다.
- 신경망 학습, 구조 라이브러리 학습, 탐색 전략 메타학습, 실제 작품 경험 학습이 서로를 강화하는 순환을 목표로 한다. 검증된 구조 발견을 가중치에 내재화하고, 향상된 모델이 다시 발견을 가속한다.
- T3 평가는 지표를 분리한다: 문법 적합, 실제 동역학 품질, 행동 목표 충족, 안정성, 학습 데이터 대비 새로움. 문법 제약을 건 기반 모델과 기존 탐색 알고리즘을 비교군으로 둔다.
- 망각 억제와 특화 향상을 함께 달성하는 방법을 비교한다(리플레이 비율, 학습량, 어댑터 분리, 다른 방식). 실패 원인에 근거해 실험한다.
- Renat Table V2 최신 엔진과 AGENT_API.md로 실제 작품을 만들고 평가한다. 중복 엔진은 만들지 않고, 공통 계약 불일치는 Table 측과 함께 해결한다.
- 프론티어 모델과 같은 조건의 비교로 실제 우위를 검증한다. P1 독립성 유지, 지표 과적합 금지.
- Rust 이관과 저자원 최적화는 지능 발전을 돕는 방향으로 계속한다. 불필요한 시스템 확장은 피한다.

## D-EXPERIENCE-2026-12-11 (사용자 22:25 지시, main 894f760 FRONTIER_EXECUTION "실행 경험 기반 지능 발전")
- 외생적 발전(외부 기술의 적법한 내재화)과 내생적 발전(자체 실험·실패·수정·발견의 내재화)을 결합한다.
- 실행 궤적 학습: 무학습 / 하네스만(실행·수정) / 최종답 SFT / 다중 단계 궤적 SFT / 실패→수정 SFT를 같은 기반·가족·토큰으로 비교한다. 신경망 향상과 시스템 향상을 구분한다.
- 환경: 기존 World/IR/Oracle/Experiment/Experience/LCE/Table을 재사용한다. 새 엔진, 기억 시스템, 에이전트 프레임워크는 만들지 않는다.
- FC-02 × TC-01 순환(탐색 → 오라클 → 학습 → 모델이 다음 탐색 개선 → 반복)을 독립 과제 가족과 복수 주기로 검증한다. 속도와 공간 확장을 구분한다.
- 실패(passthrough, not_steerable, dead) 수정은 사람이 정답을 정하지 않고, 여러 후보를 환경에서 시험해 찾는다. 평가 사례는 학습에 쓰지 않는다.
- 능력 간 간섭: 분리 어댑터를 보존하면서 순차 라우팅과 구조화된 결과 전달로 공동 문제 해결을 시험한다. 시스템 정보 교환과 가중치 내부 전이를 구분한다.
- 평가는 항목을 분리한다. greedy 반복을 독립 표본으로 세지 않는다. 새 유료 자원은 승인하지 않는다.

## D-ABSORB-2026-12-12 (사용자 23:58, 00:27 지시: 외부 결과 우선 흡수, 초경량화)
- 외부 성과를 먼저 흡수한다. 최소 검증만 하고, 결과로 채택이나 기각을 정한다.
  - 채택: Stitch, Hullyeah식 int8 점수기, 타입 제약 배선 T, 타입 표기 digest G2, law-sim 다리 v2, v3 시스템 통합.
  - 기각: CPS 영점 사용, T2, Tc, G3.
- 판정 지표에 다양성(서로 다른 통과 법칙 수)을 필수로 추가한다. 12-12에 T3의 통과 8개가 단일 법칙이었음을 정정했다.

## D-APPROVALS-2026-12-12 (사용자 10:08 "승인 대기중인 모든것 승인")
- runner에 llama-quantize, imatrix, perplexity 실행과 convert_hf_to_gguf를 허용한다. 양자화 파레토는 사전등록했다.
- 외부 전송: 프런티어 비교를 위해 잠금 V2, T3v3 평가 목표, 관측 과제를 보낼 수 있다. sealed P1과 holdout은 제외한다.

## D-FRONTIER-2026-12-12 (사용자 11:29 지시)
- 대상: GPT-6.3 Astra, Claude Opus 5.5. 필요하면 Fable 등으로 넓힌다.
- 경로: 기존 구독만 쓴다. Claude 플랜으로 로그인한 `claude -p`와 ChatGPT Plus로 로그인한 `codex exec`이며, 자식 환경에서 API 키를 제거해 API 과금을 막는다. 별도 유료 API는 쓰지 않는다.
- 외부 모델은 비교 대상일 뿐이다. 의존성, 교사, 학습 데이터로 쓰지 않는다.
- 신경망 단독, 시스템(하네스 포함), 속도, 비용, 메모리를 분리해서 보고한다.
- 전송한 세트는 EXPOSED.md에 기록하고, 오염된 것으로 간주한다. 승격 판정은 sealed P1만 쓴다.
- Codex 허용량은 사용자의 Codex 병렬 작업과 공유되므로 작게 시작한다. 실행은 GPU 대기열과 분리한다(detached).
- 설계: RENAT-AI `research/genesis/frontier-2026-12-12/PLAN.md`.
| 12-13 | Table causal editing moves from LLM reasoning to world model + active search (WM-1b adopted) | Measured 6–68× over single edit, 9/12 over equal-budget random; LLM limited to stating intent |
| 12-13 | Stop law-SFT / diversity investment against the 60 law targets | ENS: search-only passes 0.96 with 48 distinct laws; model seeds add no gain |
