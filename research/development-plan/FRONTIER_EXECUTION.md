# FC-02 — Frontier Continuity 실전 연구·운영 프로토콜

## TC-001 연계 (2026-12-09)
[창의성 초월 파일럿](TRANSFORMATIONAL_CREATIVITY.md)을 H4의 작품 기반 확장으로 사용한다. 기존 DSP/노드 기준선과 P0~P5 우선순위를 보존하고 규칙 변형·자체 발견·인간 평가가 실제 효과를 보일 때 학습 실험을 확대한다. 신규 예산이나 실측 완료 아님.
2026-12-08 / [FC-01 전략](FRONTIER_CONTINUITY.md)의 실행 명세. 아래 일정·숫자는 초기 파일럿의 제안 상한/사전등록 후보이지 성능 예측, 자동 비용 승인 또는 기존 잠금 평가 기준 변경이 아니다. 실제 수행은 승인된 자원, 권리, P0~P5 우선순위 내에서만. 구현/학습/실측 미완료.

## 0. 현재 자산과 검증 수준
- main은 전략/계약 정본. genesis/g2-lowend의 [G2 보고](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/g2-lowend/research/genesis/G2-lowend.md), [PC 런북](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/g2-lowend/research/genesis/PC-runbook.md), genesis/model.py를 읽었다. 보고된 54개 테스트, Studio, ModelBackend, 서명 큐레이션, JSONL 내보내기, PC 학습 스크립트가 재사용 후보. 본 검토에서 테스트를 재실행하지 않았다. 현행 main 계약과 호환성 확인 전 병합하지 않는다.
- G2 보고: 자체 수정 실험에서 keyword 개선 +0.015, 가족 클러스터 95% CI [0, 0.043], 유의한 개선 없음; keyword 기준선은 V2를 본 작성자가 개발하여 오염됨. 작은 자체 모델도 충분한 원리 이해를 입증하지 못함. 기존 V2를 새 학습의 정답 생성/조정에 쓰지 않는다.
- G2 보고: 80건 생성 corpus와 서명 승인 경로 있으나 인간 큐레이션/학습 미실행. 현재 PC의 GPU 학습 가능성 및 외부 모델 추론 수치 재확인 필요. 과거 보고는 현재의 완료 상태를 증명하지 않는다.
- 6GB 추론 성공과 6GB 역전파 학습은 다른 문제. GGUF는 기본 배포/추론용; QLoRA에는 학습 가능한 원본 checkpoint/지원 architecture/tokenizer가 별도 필요. 1660S FP16, BF16/Tensor Core 없음. 3090 구매/임대는 별도 승인. 외부 모델 출력 사용권, 가중치 라이선스, 데이터 동의 확인 전 학습 금지.

## 1. 연구 가설, 반증, 우선순위
H1: 실제 오류에 집중한 적법한 교사 데이터 + QLoRA가 동일 모델의 검색/도구 개선 및 자체 데이터 학습보다 미지 과제에서 더 나은 비용 대비 성능을 낸다.
H2: 이전 RENAT의 검증된 경험 replay가 새 능력 획득을 크게 저해하지 않으면서 기존 능력 회귀를 완화한다.
H3: 최소 3회 연속 개선 주기(실제 다른 능력의 유입)에서 후보의 누적 성능 향상·비용·기존 능력 보존이 단순 최신 오픈 기반 교체 또는 같은 계산 예산의 추론 개선보다 낫다.
H4: 자체 검증/탐색 및 작품 피드백을 추가한 학생이 교사의 개별 실패를 넘어서는 새로운 해를 낼 수 있다. 교사 결과 복제만으로 교사 초월을 기대하지 않는다.
H5: 새 기반이 충분히 강할 때 기존 RENAT 지식 재내재화(rebase)가 현재 기반 유지보다 품질/시간/비용 면에서 Pareto 우위를 제공한다. 반대면 기존 계보 유지.
우선: 실행 가능한 자체 오라클/공통 평가 → 표준 SFT/QLoRA + replay → 오류 표적 교사 데이터 → 필요한 경우 다중 교사·SDFT/OPD·RLVR → rebase/구조 개조. 한 단계가 실패해도 하네스·작품 개발은 계속한다. H3 미충족이면 상시 학습 전략을 중단/저빈도화하고 단순 모델 교체/도구 개선 우선.

## 2. 파일럿 과제와 데이터 설계
첫 과제는 작품 A와 연관된 DSP/노드 합성. 고정된 포트 및 구조 명세로 입력/출력을 채점한다. 예: 샘플레이트·시간상수·단위 변환, 안정적인 1차 필터/포락선, 다중레이트 제어 및 신호 연결, 신호 반응의 인과 설명. 사용자가 새 기능을 요구할 때 실제 실행 가능한 모듈을 생성하는 능력까지 순차 확장. 숫자 맞추기만으로 초학제 창의성을 주장하지 않는다.
- 개발 세트 60문항(6개 원리 가족×10)과 파일럿 잠금 60문항(학습과 다른 6개 원리/작품 가족×10), 일반/이전 능력 회귀 60문항. 개발 세트는 공개 조정용, 잠금은 독립 평가 담당만 접근. 같은 수식의 파라미터만 바꾼 사례를 서로 다른 가족으로 세지 않는다. 작은 표본/가족 수의 불확실성을 보고; 제품 수준 결론은 독립 20개 이상 가족/200문항 이상을 목표로 확대하고 power 검토.
- 데이터: 초기 승인된 200~500개 사례(새 과제 70%, 과거 경험 replay 30% 제안); 샘플링 비율은 별도 비교, 동일 총 토큰 기준. 1~2개의 적법한 교사를 순차 실행하고 학생의 실제 실패에서 출발해 정답, 짧은 근거, 반례/수정, 코드/실행 결과를 얻는다. 독립 Python 수치해석/DSP 테스트, 스키마 검사, 물리 제약으로 검증. 미학 데이터는 인간 승인 및 AQB/ACS 평가 분리. 장문 추론의 효율은 별도 실험.
- Experience 기존 레코드에 candidate_id, family_id, source/revision, license/consent, original prompt, student output/error, teacher output, verified answer, oracle/version/result, split, token counts, approval, artifact hash를 연결. 기존 manifest와 중복 저장 금지. 학습 후보는 rights+quality+dedup+family exclusion+서명 통과만. 교사 오류/실패율도 보존. 잠금 문제는 교사에게도 노출 금지.
- 창의성 확대: 작품 A/B를 대상으로 미지 원리 전이 과제와 실제 렌더/편집/인과 검증을 추가하고, 최소 2명 독립 인간 평가자의 블라인드 짝비교 및 불일치 보고를 목표. 확보 불가 시 전문 미학/인간 창작 증진은 미측정으로 명시.

## 3. 실제 실험군 및 실행 순서
비용 통제 위해 단계적으로 실행하며 전부 동시에 수행하지 않는다.
B0: 기존 규칙/실행 알고리즘; B1: 학습하지 않은 기준 학생; B2: B1+동일 검색/도구/검증 하네스; B3: 실제 접근 가능 최신 강한 참조 모델 2개 이상(조건·비용·접근권 기록; 확보 실패 시 평가 미완료); B4: 가장 적합한 최신 오픈 기반 그대로.
T1: 동일 학생 + 자체 검증 데이터 SFT/QLoRA; T2: 동일 학생 + 적법한 단일 교사 데이터; T3: T2 + replay(동일 총 토큰 수와 steps/예산, 0% vs 30%); T4: T3 + 두 교사(동일 토큰/교사 생성 비용 별도); T5: 장문 근거 vs 짧은 검증 근거 또는 SDFT/OPD(필요성 및 학습 도구 확인 후); T6: 선택적 rebase vs 기존 기반 유지, 같은 RENAT 데이터/예산/하네스; T7: 필요 시 RLVR/구조 연구.
먼저 B0~B2 및 가능한 B3/B4 → T1/T2 → 유효 후보 T3 → 유의미할 때 T4~T7. 학생 모델 자체 향상은 도구 없이 B1과 비교; 시스템 성능은 B2와 비교. 기준선과 후보는 같은 정보/시간/토큰, 공정한 공식 템플릿, seed 및 디코딩 설정을 기록. 실제 제품의 독립 실행 시험은 별도. 초기 스크리닝은 개발 세트, 최종 1~2개 후보만 새 잠금 세트; 다음 주기 새로운 미지 가족을 독립 평가 담당이 사전등록. 기존 D-007 잠금 기준은 그대로 유지.

## 4. 자원별 실제 운영
### 6GB GTX 1660 SUPER / RAM16GB
- GPU 추론용 GGUF와 학습용 checkpoint 분리. 현재 코드/계약 정합, nvidia-smi/driver/CUDA/torch/bitsandbytes 호환, disk free, llama-bench 실제 baseline. FP16 및 gradient checkpointing. 학습과 Studio/교사 추론은 순차 실행. 처음 0.5~1.5B급으로 20~50 step 스모크; 2~4B는 실측 여유 있을 때만. 배치 1, context 256~512부터, 최대 VRAM 및 loss/NaN/체크포인트 재개 확인. 4B 적합성은 미확인. GPU OOM 반복 시 중단하고 작은 모델/CPU 데이터 작업으로 전환.
- 기존 PC 런북에서 확인된 호출: python -m unittest discover -s tests ; python scripts/pc/calibrate.py --bench <llama-bench> --gguf <path> --model <지원 ID> --quant <quant> ; python -m genesis bench --planner openai --url http://127.0.0.1:8080/v1 --model local --out var/pc/bench-fc.json ; python scripts/pc/qlora_train.py --dry-run --data <approved.jsonl>. 실제 train 옵션은 해당 브랜치 스크립트 --help와 코드 재확인. 기존 벤치 V2는 역사적 회귀 전용; FC 새 평가 연결은 구현 과제.
- 첫 파일럿 상한 제안: 총 GPU 8시간(추론·학습·평가 포함), 외부 유료 호출/임대 0원, 사람 큐레이션 2시간, 신규 디스크 20GB 이내 또는 가용량 중 낮은 값. 권리 있는 교사를 로컬에서 실행 못하면 자체 오라클 데이터로 T1만 수행하고 T2는 blocked. 예산 소진 시 중단 및 다음 승인.

### 24GB RTX 3090급
- 7~8B급 학습 가능 후보 1개를 기준으로 NF4 QLoRA, rank 8/16, microbatch 1, gradient checkpointing, context 512~1024, 1 epoch부터. FP16/BF16 실제 지원·안정성 측정 후 선택. 14B 이상은 학습 메모리/처리량 스모크 통과 후. 추론에 들어가는 35B/74B MoE가 학습 가능한 것은 아니다. teacher와 student 동시 GPU 적재 금지 기본; 오프라인 생성 후 순차 학습.
- 첫 본 파일럿 상한 제안: 총 GPU 40시간(기준선 8, 교사/데이터 8, 훈련 16, 평가/재현 8), 신규 디스크 100GB 또는 가용량 중 낮은 값, 유료 교사/임대 0원 기본(별도 승인 시 명시 상한 설정), 사람 큐레이션/검토 4시간. 2개 seed 재현이 예산 내 불가하면 탐색 결과로만 보고. 전력은 벽전력 측정 가능 시 kWh 및 실제 요금 기록. 예: 평균 시스템 400W ×40h=16kWh, 실제 단가/가정 누진 별도. GPU 학습 20~50 step의 실제 tokens/s로 예상 소요 추정; 상한 넘으면 토큰/모델 축소하거나 승인 대기.
- 학습량 예시 300개×평균 512토큰×1epoch=153,600 처리 토큰; 50/100/200 train tokens/s일 때 순수 학습 약 51/26/13분. 이는 산술 예시이며 실제 GPU 속도 보장 아님. 로딩, 검증, 데이터 생성, 실패, 평가, 저장 별도. loss 감소만으로 성공 판정하지 않는다.
- 2028 업그레이드 후에는 측정 병목에 따라 확대. 무조건 더 큰 모델/전체 학습/대형 교사 추론을 선택하지 않는다.

## 5. 의사결정/실용성/지속 가능성
초기 파일럿의 사전등록 후보(기존 잠금 D-007/권리/보안·복구/편집 hard gate를 대체하지 않음): 미지 목표 가족 평균 개선 +5%p 이상 및 가족 단위 paired bootstrap 95% 하한 >0; 이전/일반 핵심 가족은 -5%p 비열등(신뢰구간 하한 기준; 부족하면 미확인), 중대 위반 0; 비용 상한 준수, 동일 예산 최선 단순 대조군 대비 실용적 우위. 60문항/6가족에서 이 기준을 입증하기 어렵다면 후보를 승격하지 않고 별도 새 가족/표본 확장 승인; 탐색 효과와 확증 구분. 최종 주장에는 독립 추가 평가와 최소 2 seed 재현. 작품 품질/창의성은 AQB 인간 평가 전 주장 금지.
- 증류의 경제성: 총 증분비용 = 교사 생성 + GPU/전력 + 데이터 큐레이션 + 검증/재평가 + 유지/저장 + 사람 시간(시간 별도 보고). 같은 성능의 새 기반 교체/추론 개선 비용과 비교. 재사용이 많은 반복 작업의 단위 성공 비용 C_success=총 추론·수정 비용/성공 건수. 학습의 추가 초기 비용 F를 반복 작업 절감액 s로 회수하려면 N>=F/s (s>0일 때만; 질적 개선은 별도 보고). 예: F 3만원, 건당 절감 100원 → 300건. 가상 예시, 실제 API 단가/전력 아님.
- 학습 승격 vs 시스템 개선: T2/T3가 B2/B4보다 실용적 이득 없으면 외부 지식/도구·기반 교체 우선. 현재 RENAT 유지·rebase 둘 다 이득 없으면 기존 유지. 교사 자체 오류/권리 불명/학습 회귀/예산 초과 시 즉시 중단. OOM/NaN/체크포인트 손상은 fail/blocked; 원본 보존.
- 동시대 상대 우위: FC-01 Δ_i, 추격 소요, 미회복 기간 및 승격 후 평가를 기록. 최초 3주기 중 2개 이상에서 순효과 입증 및 3주기 누적 기존 능력 비열등, 운영 예산 준수의 초기 지속 가능성 기준을 제안. 충족 못하면 상시 학습 정책 보류/주기 축소. 3주기 성공도 앞으로 영원히 우월하다는 증거 아님.
- 새 릴리스는 후보 등록만; 1주 최대 30분 저비용 조사 제안, 월 1회 최대 2시간 비교 검토 제안. 즉시 시험 트리거: 개발 가족의 뚜렷한 개선(+5%p 제안), 기존 모델에서 반복되는 고비용 오류 해소, 또는 같은 품질에서 지연/메모리/비용 20% 이상 절감의 신뢰할 근거. 실제 동일 조건 미확인 시 관찰만. 연구 과제/사용자 창작 일정에 따라 연기 가능. 미승격 모델을 자동 배포하지 않는다.
- 운영 산출물은 기존 research/experiments.md, failures.md, findings.md, model-lineage.md 및 Experience/Experiment/Release 포인터. 각 회차 한 줄: 날짜/참조 버전/과제 가족/학생 parent/가설/데이터 hash/기준선/후보/CI/비용·GPU시간/실패/판정/다음 조치. 매주 별도 문서·새 스케줄러·서비스 만들지 않는다.

## 6. 시작 순서 및 완료 증거
A. P0/P1: 현행 계약과 g2 구현 호환 검토, 하드웨어 실측, 기준선 실행, FC 데이터 가족·오라클 설계 및 분리. 기존 PC-runbook 스모크/큐레이션 재사용. 산출물: 실제 환경 로그, benchmark manifest, 평가 분할 hash, 비용 기록. 미실측이면 P2로 넘어가지 않는다.
B. P2: 좁은 과제 corpus 승인 및 T1/T2 1회. 6GB는 가능 범위에 한함. 산출물: 학습 로그, base+adapter hash, resume 및 독립 실행, 비교표. 결과 없으면 보류.
C. P2/P3: T3 replay와 2 seed 재현, 새 가족 잠금 평가, T4 필요성 판단. 산출물: 후보 승인/기각 기록 및 회귀 증거.
D. P3 이후: 두 번의 실제 외부 발전 사건 또는 독립된 능력 유입에 반복 적용. 3주기 H3 판단, B4 비교. P4/P5는 이 증거 및 자원 확보 후 선택적 rebase/고급 기술/독립화. 작품 우선순위 유지.
현 단계에서 A~D 모두 본 문서 기준 미실행. PC 접근 없이 실제 학습 성공/우위/지속 가능성 판정 불가. 계획 검토와 코드/문서 존재 확인은 실증을 대신하지 않는다.

## 7. 근거 검토 (2026-12-08)
- QLoRA, NeurIPS 2023: https://papers.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html — 65B를 48GB GPU에서 adapter 조정한 연구, 24GB에서 74B 전체 학습 가능 증거 아님.
- PEFT/TRL 공식 가이드: https://huggingface.co/docs/trl/main/en/peft_integration — 지원된 QLoRA 구현 사용. bitsandbytes NF4/FP4 지원 GPU 범위 https://github.com/huggingface/transformers/blob/main/docs/source/en/quantization/bitsandbytes.md ; 개별 모델/드라이버 호환 미확인.
- Distillation Scaling Laws, ICML 2025: https://proceedings.mlr.press/v267/busbridge25a.html — 교사/학생 계산 예산 배분이 중요, 교사 추론 비용 포함.
- Self-Distillation Enables Continual Learning, ICML 2026: https://proceedings.mlr.press/v306/shenfeld26a.html — on-policy self-distillation으로 망각 완화 보고. 우리의 모델/과제/자원에서 재현 필요; 초기 필수 채택 아님.
- Scale or Reason?, EMNLP 2026: https://aclanthology.org/2026.emnlp-main.776/ — 동일 FLOPs에서 일반 instruction tuning이 대다수 조건에서 Pareto 우위/근접; 장문 추론 증류를 자동 선택하지 말 것.
- When Do We Need On-Policy Distillation?, 2026 preprint: https://arxiv.org/abs/2610.11291 — offline student rollout 활용이 유리한 조건 보고; 미검증 후보 연구이며 기본 SFT 대비 실측 후 고려.
