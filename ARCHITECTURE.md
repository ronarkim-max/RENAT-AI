# 아키텍처

## 2026-12-12 — 독립 예술 지각·추론 지능 (아키텍처)
[상세 기술 조사·흡수 계획](research/development-plan/ARTISTIC_PERCEPTION.md). Astra의 공개 시청각 직접 이해·능동적 재관측·장시간 추론·공학 능력을 목표 능력으로만 참조한다. Astra/API/SDK/출력 호출을 제품·학습 의존성으로 도입하지 않는다. 공개된 OmniAgent(ICML/Audio-Guided 별개), WeMM, Qwen Omni, Nemotron Omni, SONIC 및 전문 인코더/통합 연구를 권리·효율·실제 품질에 따라 선별·개조·융합·내재화한다. 기존 Genesis 4계층과 Table ABI의 선택 관측/시간 정렬·binary handle·compact typed return, 불확실성/증거/예산 및 실행 경험에 흡수. 구조화 관측 기준선과 학습된 잠재 융합을 분리 검증; 새 하네스/DB/조직 금지. 독자 가중치·극한 경량화·예술 프론티어 우위 목표 유지. 계획 변경이며 구현/실측/승격 완료 아님.

## 2026-12-12 — AI-native 표현 및 관측 최적화
[Sculta 및 다매체 선행 통합 연구](research/development-plan/TECHNOLOGY_PORTFOLIO.md#2026-12-12--ai-native-표현-최적화와-극한-지능시스템-압축-sculta-계열). 기존 정본/Op/ABI에 compact typed action·scope/semantic resolver/관계 표현, constrained decoding, selective context·typed return·delta/digest를 검토한다. 기존 컴파일러/도구/거래/검증기에 흡수하고 새 독립 언어 실행 엔진·정본·agent router를 강제하지 않는다. 기존 raw/새 기능 합성/LCE·보호·회귀 유지. 목표 기반 실행·캐시·적응형 preview는 순수/오프라인·안전 범위에서 기존 Table 실행기에 위임. [Table 정본 기술 조사](https://github.com/ronarkim-max/Renat-table-v2/blob/f38993c031805cd179b55c05be5008a776822b32/docs/TECHNOLOGY_PORTFOLIO.md).

## 2026-12-11 — 구조적 융합 및 표현 병목
[외부 성과 우선 정책](research/development-plan/TECHNOLOGY_PORTFOLIO.md#현행-최상위-방법론--외부-성과-우선-2026-12-11). 조합체는 외부 호출을 나열한 래퍼가 아니라 기술·의미·상태·제어·실행 및 필요한 가중치·표현의 융합이다. 타입·스코프·심볼 제약/결정론적 ID/포트 계약, 구조적 action/patch IR의 선행 연구와 공개 구현을 먼저 조사한다. JSON Schema/동적 타입 제약/단계별·patch 표현의 필요한 최소 비교로 기존 IR의 병목을 제거하되 불가능한 구조만 제한하고 새 기능·문법 발명 경로(LCE)를 보존. 기존 Table 3-Primitive/Override/pin/직접 편집/AI 없는 실행·실시간 안전 유지. 공개 라이브러리 재사용 가능; 중복 코어/조직 금지. 잠재 표현 교환은 별도 후보, 구조화 전달 기준선 및 호환·정렬 검증 우선.

## 2026-12-11 — 실행 환경과 능력별 학습 연결
기존 Creative World/IR/오라클/Experiment를 환경으로 재사용하고 필요 시 episode/step/observation 계약만 추가한다. Table 연결은 기존 LCE/ABI·사용자 승인·revision·pin 경계를 지킨다. 공유 기반 위 분리 adapter의 순차 라우팅과 구조화된 결과 교환을 비교; 가중치 병합/자동 분류는 별도 실험. 새 실행 엔진·DB·에이전트 조직 금지. [구현 경계](research/development-plan/FRONTIER_EXECUTION.md#2026-12-11--실행-경험-기반-지능-발전-fc-02--tc-01).

## 현행 Table 공통 구조와 책임
[2026-12-06 공동 결정](research/decisions.md) 적용. 현행 정책 우선; 문서 명세이며 실측 완료가 아니다.
[Table 3-Primitive Core](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ARCHITECTURE.md)와 [공통 LCE](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/LIVE_CREATIVE_EXTENSIBILITY.md). World Graph & Revision, Typed Capability ABI, Execution Islands가 정본·행동·실행 경계. AI 기존 Genesis 4계층 유지, 별도 정본·runtime/하네스/기억 추가 금지. UCR/IR/Module Protocol은 공통 버전/fixture/호환성·migration. 실제 버퍼는 binary/handles. 구조적/실행 재현성/결과 보존 구분, AI 제안은 검증 diff만. 보호 대상 불명/충돌 시 원본·핀/출력 보존·명시 대기. 고급 연산은 실시간과 분리. P0~P5 및 모델 연구 독립 진행.

---

[Clean Start 결정](research/decisions.md#d-genesis-clean-start-2026-12-04) 적용. 기존 Genesis 구현을 보존하며, 폐기된 0.1/CWI 코드의 무검증 병합 금지.

[Genesis](GENESIS.md) 4계층을 단일 프로세스 중심의 모듈 구조로 구현한다. 새 모듈 경계를 설계하고 구현한다. 과거 renat/core.py, model.py, ucr.py, runtime.py, render.py 및 접점은 연구 참조이며 필수 코드 기반이 아니다.

| 계약 | 필수 필드/동작 |
|---|---|
| ModelManifest | upstream/revision, architecture, tokenizer/template/hash, license, weights/hash, runtime/version, precision, modality, resource envelope |
| ModelBackend | load/infer/structured output/capabilities/cancel/unload/health; 학습과 추론 분리, 오류와 자원 실측 |
| Creative IR/UCR | work/revision, intent/protected ranges, world/clock/units, node/port/state/law/causality, asset rights/hash, seed, executor version, edit diff |
| Experience | task/work revision, context sources, action/observation/verification, feedback, failures, rights, family/split, model/run |
| Experiment | hypothesis, baseline, code/data/model hash, budget, isolated run, metrics, evidence, decision |
| Release | parent checkpoint, artifact hashes, benchmark/rights gate, activation and rollback pointer |

하나의 공통 코어로 Table과 독립 UI/CLI/API/MCP를 제공. UCR 0.2의 V1 왕복은 V2 Creative IR 호환성을 확인하기 전 동일시하지 않는다. 실행기는 DSP/그래픽/물리/실제 장치 어댑터와 분리; 모델 출력은 검증된 스키마 및 권한을 통과해야 한다. 생성/편집은 원본 보존, undo/redo 및 결정적 리플레이. 오디오 실시간 콜백에는 모델 추론·파일 I/O·학습을 넣지 않는다. 추론/학습·렌더가 동시에 자원을 독점하지 않도록 프로파일별 제한을 둔다. 전문 인코더/헤드나 latent MoE는 병목 증거와 호환 실험 후 확장. 새 서비스·중복 메모리 저장소·다중 에이전트 조직 금지.

## 2026-12-05 공동 확장
[RENAT AI 확장 능력](CAPABILITY_SYNTHESIS.md) · [Table LCE-01](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/LIVE_CREATIVE_EXTENSIBILITY.md). 기존 계약에 Module ID/version/hash, typed port/parameter/lifecycle/state, dependency lock, permissions/budget, source/provenance/tests/evidence를 추가하되 중복 IR/registry 금지. Capability Synthesis Loop는 Intelligence Core와 Creative World의 기능, Capability Learning은 Experience & Evolution에 포함. Table은 실제 상태/실행/transaction/UI 소유, AI는 같은 명령을 통해 편집. standalone은 공통 규격/fixture 재사용. 외부 Worker, 캐시, 증분 검사, 구조 제약은 필요한 만큼. 별도 실행 플랫폼/다중 하네스 없음.

## V2-NATIVE-01 책임 경계
개방형 진화와 역설계는 RENAT AI의 연구·합성 책임이다. Table은 독자 실행·직접 편집과 검증 근거를 제공한다. 분야별 연구의 예시를 기본 제품 기능으로 요구하지 않는다. [AI 역할](CAPABILITY_SYNTHESIS.md) · [UCE 현행 설계](https://github.com/ronarkim-max/Renat-table-v2/blob/4bba523b807dcbb823bcf137ba8d7946b3c9f786/docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md).

## ACS-01의 Genesis 흡수
[AI 특화 계약](ADAPTIVE_CREATIVE_INTELLIGENCE.md). Intelligence Core는 의도/열린 선택과 후보 탐색, Creative World는 실제 인과·축/제약 mapping·실측, Experience & Evolution은 pin/reuse 및 검증된 일반화, Adaptive Compute는 예산 내 sweep/cache/preview. 공통 IR/ABI/UCR/Experiment Record 및 LCE 사용, 별도 에이전트·모델·기억·실행기 금지. Table은 상태와 실행의 권위를 유지하고 standalone은 동일 계약.
