# 아키텍처
[Genesis](GENESIS.md) 4계층을 단일 프로세스 중심의 모듈 구조로 구현한다. 기존 renat/core.py, model.py, ucr.py, runtime.py, render.py 및 CLI/API/MCP/UI는 재사용 후보이며 실제 브랜치 검증 후 통합한다.

| 계약 | 필수 필드/동작 |
|---|---|
| ModelManifest | upstream/revision, architecture, tokenizer/template/hash, license, weights/hash, runtime/version, precision, modality, resource envelope |
| ModelBackend | load/infer/structured output/capabilities/cancel/unload/health; 학습과 추론 분리, 오류와 자원 실측 |
| Creative IR/UCR | work/revision, intent/protected ranges, world/clock/units, node/port/state/law/causality, asset rights/hash, seed, executor version, edit diff |
| Experience | task/work revision, context sources, action/observation/verification, feedback, failures, rights, family/split, model/run |
| Experiment | hypothesis, baseline, code/data/model hash, budget, isolated run, metrics, evidence, decision |
| Release | parent checkpoint, artifact hashes, benchmark/rights gate, activation and rollback pointer |

하나의 공통 코어로 Table과 독립 UI/CLI/API/MCP를 제공. UCR 0.2의 V1 왕복은 V2 Creative IR 호환성을 확인하기 전 동일시하지 않는다. 실행기는 DSP/그래픽/물리/실제 장치 어댑터와 분리; 모델 출력은 검증된 스키마 및 권한을 통과해야 한다. 생성/편집은 원본 보존, undo/redo 및 결정적 리플레이. 오디오 실시간 콜백에는 모델 추론·파일 I/O·학습을 넣지 않는다. 추론/학습·렌더가 동시에 자원을 독점하지 않도록 프로파일별 제한을 둔다. 전문 인코더/헤드나 latent MoE는 병목 증거와 호환 실험 후 확장. 새 서비스·중복 메모리 저장소·다중 에이전트 조직 금지.
