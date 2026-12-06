# 아키텍처

## 현행 Table 공통 구조와 책임
2026-12-06 최종 외부 검토 반영. 기존 Genesis, Clean Start, 독립화 목표, 권리·승인·잠금 평가 및 역사 기록 유지. 아래 현행 정책은 이전 일정/시간 목표/고정 장비 해석과 충돌할 경우 우선한다. 문서 반영이지 구현/학습/실측 완료가 아니다.
[Table 3-Primitive Core](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/ARCHITECTURE.md)와 [공통 LCE](https://github.com/ronarkim-max/Renat-table-v2/blob/52da78be6b8b36a788e55241557c7255a7a24a08/docs/LIVE_CREATIVE_EXTENSIBILITY.md). World Graph & Revision, Typed Capability ABI, Execution Islands가 정본·행동·실행 경계. AI 기존 Genesis 4계층 유지, 별도 정본·runtime/하네스/기억 추가 금지. UCR/IR/Module Protocol은 공통 버전/fixture/호환성·migration. 실제 버퍼는 binary/handles. 구조적/실행 재현성/결과 보존 구분, AI 제안은 검증 diff만. 보호 대상 불명/충돌 시 원본·핀/출력 보존·명시 대기. 고급 연산은 실시간과 분리. P0~P5 및 모델 연구 독립 진행.

---


**2026-12-04 Clean Start 결정:** Genesis는 기존 구현 브랜치를 이어서 개발하는 프로젝트가 아니다. main의 현행 명세에서 새 genesis 작업 브랜치와 신규 소스/테스트를 설계한다. 기존 renat-0.1 및 renat-0.1-cwi 브랜치를 merge/cherry-pick하거나 기존 코드 구조를 기본값으로 삼지 않는다. 과거 연구·실측·실패·권리 기록은 보존하며 참조 자료로만 활용한다. 검증된 알고리즘·테스트 사례·공통 Table 계약 및 외부 오픈소스는 새 구조에 적합하고 권리가 확인될 때 독립적으로 재사용할 수 있다. 과거 소스의 선택적 이식은 신규 구현 대비 명확한 이점과 호환성을 입증한 경우에만 별도 기록한다. 강제 삭제·초기화·역사 재작성 금지. 이 결정은 충돌하는 이전 재사용/통합 지시보다 우선한다.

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
