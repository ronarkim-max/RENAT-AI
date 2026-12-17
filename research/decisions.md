# 의사결정

> **2026-12-04 현행 개정:** D-FOUNDATION-2026-12-04: 사용자 승인 차세대 기반 Nemotron 3.5 Bolt 74B-A9B. 기존 Qwen 0.1 선택과 실측은 역사적으로 유효. 대안·권리·재검토 조건은 통합 명세 참조. [통합 전환 명세](development-plan/FOUNDATION_TRANSITION_2026-12-04.md).


- D-001 · 2026-12-04 · RENAT AI 비공개 GitHub 저장소를 단일 원본으로 선택. Obsidian은 같은 작업 사본을 읽는다. 수동 복사/자동 동기화 서비스는 채택하지 않는다. 여러 기기의 편집 충돌이 실제 반복되면 재검토.
- D-002 · 2026-12-04 · 독자 가중치의 창작 AI가 목표. 외부 모델 다운로드만으로 완료 아님. 실제 능력과 권리가 검증될 때만 다음 모델 계보로 진행.
- D-003 · 2026-12-04 · 운영 조직과 에이전트 관리는 범위 밖. 가중치/데이터·원본은 분리, 검증 근거와 텍스트만 저장소에 축적.


## D-GENESIS-2026-12-04 — 전면 개편
사용자 승인: 이전 개발 계획 중단, 4개 통합 계층 및 G0~G6 게이트로 대체. 이전 기록 유지. Nemotron 74B는 첫 주력 후보이며 G1 실측/권리/학습 가능성에 의해 확정 또는 교체. 기존 0.1/CWI 결과 보존, 실제 실행 담당자는 작업 중단 및 체크포인트 확인 필요. [현행 헌장](../GENESIS.md).


## D-GENESIS-CLEAN-START-2026-12-04
**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.

## D-G0-2026-12-04 — Genesis G0 구현 결정 (에이전트 제안, 사용자 검토 대기)
- 신규 단일 패키지 `genesis/`(Python + numpy만). 이전 브랜치 코드 미참조·미이식.
- Creative IR `renat.genesis.ir/0.1`: law에 `mode`(physical|artistic)와 `source_domain` 필수 — 물리 예측과 의도적 법칙 변형을 계약으로 구분.
- 잠금 평가 `plan-rai-v1`, `plan-rai-probe-v1` 생성(locked_by agent, human_review pending). 기존 Creative Bench v0는 변경하지 않음.
- 승격은 `human:` 승인자만. 자체 tiny 모델은 후보로만 등록.
- G1 후보 압축 제안: Nemotron 3.5 Bolt 74B-A9B vs Qwen3.8-27B(Apache-2.0) + 학습 스모크용 소형 Bolt. [기술 조사](genesis/technology-scan-2026-12.md)
## D-LATENT-REASONING-2026-12-04
사용자는 언어를 거치지 않는 사고에 관심을 표명하고 성능 저하 및 구현 난이도를 우려했으며, 하이브리드 잠재 추론 연구 후보의 기록을 승인했다. 기존 언어 추론을 보존하고 Soft Thinking/LRT 우선 소형 실험, COCONUT/Huginn 비교, 멀티모달 잠재 표현 장기 탐색. 실제 품질·효율 검증 없이 기본 추론 변경 금지. Absolute Zero/POET는 보조 참고. [상세 연구](development-plan/LATENT_REASONING.md).

## D-G1P-2026-12-04 — G1-prep 구현 결정 (에이전트 제안, 사용자 검토 대기)
- Creative Bench V2를 실행 기반으로 신규 잠금(V1 보존). 채점기 파일(world/laws/compile/bench) 변경 시 새 버전 이름으로만 재잠금.
- 승격 승인은 Ed25519 서명만 유효. 실제 신뢰 루트는 저장소 밖(RENAT_TRUST_ROOT); 저장소 `trust/approvers.json`은 빈 템플릿.
- 연구 코드는 strong 샌드박스에서만 실행. 평가는 샌드박스 예측 + 신선 프로세스 채점.
- Hybrid Latent Reasoning: 소형 실험에서 기본 경로 변경 근거 없음 → 언어 경로 유지, G1 대형 재현 대기.
- 신규 의존성: jax(CPU), cryptography. 대형 모델 다운로드·임대 비용은 승인 전 미실행.

## D-G2-2026-12-04 — 저사양 우선 실사용 경로 (에이전트 제안, 사용자 검토 대기)
- 실사용 기본: GTX 1660S에서 Qwen3.5-4B Q4_K_M(GPU 전량) + RENAT Studio. 품질 모드 9B IQ3_XXS, 대형 연구 35B-A3B IQ2_XXS + --n-cpu-moe. 모두 PC 실측 후 확정.
- 자체 seq 트랜스포머 확장 중단(연구 체크포인트 보존). 독자 가중치는 서명 큐레이션 데이터 기반 renat-derived QLoRA부터.
- Hybrid Latent Reasoning 연구 우선순위 하향, 언어 경로 유지.
- 데이터 큐레이션도 서명 승인 필수, 신뢰 루트는 저장소·/tmp 밖 + 권한 + SHA-256 핀.
- Table V2와는 UCR 0.1 제안으로 계약; Table 저장소 무수정.

## D-PC-EXECUTION-2026-12-04
G2-lowend 후 사용자 승인: 로컬 모델 무료 다운로드·필요 의존성 설치·실행·평가·권리 확인 데이터 학습 실험. 유료 자원/외부 전송/인간 서명 대행은 제외. [실행 승인 범위](genesis/PC-APPROVAL.md).

## D-LCE-2026-12-05 — 사용자 승인
RENAT AI와 Renat Table V2를 Live Creative Extensibility 방향으로 통합 설계. 단일 AI 중심 판단·연구·코드 합성·학습, Table 공통 실행·직접 편집·자동 UI, 기존 ABI/IR/UCR 재사용, 외부 원리 선택적 흡수. 일반 통합 5–10분 및 복잡 초기 60분 목표(미실측), 미지 분야 독립 평가. [AI 상세](../CAPABILITY_SYNTHESIS.md) · [공통 계약](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md). 기존 Clean Start·모델 후보·독립 가중치·권리·예산 경계 및 역사 보존. 실제 설치/코드 변경/훈련 완료가 아님.

## D-V2-NATIVE-2026-12-05 — 사용자 확정
[Table 결정 V2-NATIVE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/DECISIONS.md#v2-native-01--2026-12-05--사용자-확정)과 [공통 LCE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md)을 적용한다. RENAT AI는 개방형 진화·역설계·능력 합성, Table은 독자 실행·직접 편집·관측과 가역 적용을 맡는다. 인공생명·뇌 시뮬레이션은 사례 연구로 보존한다. UCE/ICP의 기록을 참조하고 독립 검증 및 외부 도입 승인 조건을 충족해야 한다. Clean Start 및 모델 계보는 기존 기준을 따른다.

## D-LCE-AI-L1-2026-12-05 — 구현 판단(사용자 지시 범위)
LCE-01 §4를 실행 가능한 초안 스키마 `01-draft.1`과 공동 fixture로 구현. 모듈은 새 IR 키 없이 `assets(kind=module)`로 참조하고, 잠금 grader 파일(world/laws/compile/bench)은 건드리지 않는다. RENAT Studio는 standalone 경로로만 유지하고 편집 UI 기능은 추가하지 않는다(Table 소유). 계약 버전 고정은 Table 측 같은 fixture 실행 후. [검토](genesis/lce/LCE-gap-2026-12-05.md)

## D-OPS-2026-12-17 — 연구·개발 운영 체계 개편 (사용자 12-17 10:30)
- **역할:**
  - 김재희: 소유자, 최종 결정.
  - GPT: 총괄. 현황·전략 종합, 사용자 명령·승인 전달.
  - Gemini·Claude 설계팀: 조사, 설계, 반증. 1일 1회 토론, 필요 시 집중 검토.
  - Claude AI·Codex AI·Claude Table: 자율 개발팀.
- **이 저장소(Claude AI)에 적용하는 방식:**
  - 기존 승인 범위 안에서는 연구 방향·실험·구현·검증을 자율로 진행하고, 지시를 기다리지 않는다.
  - GitHub가 단일 정본이다. 상태와 실패는 HANDOFF.md, failures.md, RESULTS-*, 이 decisions.md에 남긴다.
  - 보고는 짧게 GitHub 경로·커밋으로 한다.
  - 병목, 새 가능성, 승인 필요 사항은 HANDOFF의 해당 회차 '다음/승인 필요' 줄에 명확히 남긴다.
  - 자기 검증을 독립 감사로 간주하지 않는다. 중요한 성과는 다른 팀의 교차 검증 대상으로 표시한다.
- **유지:**
  - 기존 목표·계약·승인 정책(비용, 외부 전송, 권리, 잠금 평가, 승격)과 진행 중 작업(E1, ARR, CREATE, REV)을 유지한다.
  - E1~E4는 추가 연구 자산이며 대체 계획이 아니다.
  - 새 관리 문서나 오케스트레이션 시스템은 만들지 않는다.

## D-FOCUS-2026-12-17 — RENAT AI focus; Codex joins core intelligence research (user 12-17 20:37 KST)
- **Resources:** Table's general development is paused. Development resources and usage go to RENAT AI.
- **Claude AI leads creative intelligence itself:**
  - real creative ability and artistic judgement;
  - search, reverse design, causal reasoning, and inventing new expression rules;
  - experience learning and self-improvement;
  - cross-media transfer;
  - internalising system-discovered intelligence into networks;
  - real creative gains against contemporary frontier models.
- **Codex AI:** own network architectures, latent reasoning, intelligence fusion, extreme lightweighting, and
  fundamental model performance. Roles are not limits. Each team uses the other's results.
- **Kept:** E1, ARR, ALIFE and other valid lines are neither stopped nor reset. Prefer stronger external techniques
  over repeating failed approaches. Use Kaggle and acceleration within existing approvals and limits. Real progress
  matters more than the number of experiments.
- **First action under this decision: INT-1** (research/genesis/int1-2026-12-17/PREREG-INT1.md). It absorbs SOAR and
  CodeIt (self-improving LLM program search with hindsight relabelling): RENAT's own law-search experience goes into
  a pretrained LLM that writes whole laws, on Kaggle T4.
- **Joint points for Codex:**
  - INT-1 LoRA adapters and the hindsight data (private dataset ronarkim/renat-int1) as a substrate for
    latent-reasoning or fusion variants.
  - E1 trajectories (101k) and the F surrogate as a world-model target.
  - ACCEL-1 results (Unsloth 2.9×, VRAM 0.63×) for any LoRA work.
