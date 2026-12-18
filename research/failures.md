# 실패와 검증 공백

| ID | 종류 | 증거 | 다음 |
| --- | --- | --- | --- |
| F-001 | 이전 결과 주장 범위 제한 | 같은 프로세스 디스크 복구는 별도 실행 재시작을 입증하지 않음 | 독립 프로세스와 중단 기록 시험 |
| F-002 | 미검증 | 실제 모델, 렌더러, Renat Table 통합 결과 없음 | 창작 과제 및 실제 모델 평가 준비 |

이 항목은 제품 오류 발생 보고가 아니라 측정 공백이다. 실제 실패가 나오면 재현 명령·관찰·원인 가설·패치·독립 재검증을 별도 기록한다.
| F-G0-01 | 설계 결함(수정됨) | RAI 평활이 중앙 이동평균이라 입력 변화 전에 반응 | 인과 EMA로 교체, 테스트 `test_competition_is_causal` |
| F-G0-02 | 평가 판별력 부족 | plan-rai-v1 잠금·dev 모두 천장(1.000), H-G0-01 판별 불가 | 원리 가족×매체 홀드아웃·실행 기반 채점의 v2 신규 잠금 |
| F-G0-03 | 환경 차단 | download.pytorch.org 403, GPU 없음 | numpy 경로로 G0 수행; G1은 자원 확보 후 |
| F-G0-04 | 미검증 | 인간 블라인드 평가, Table V2 계약, 대형 모델 | 평가자·저장소·장비 확보 |
| F-G0-05 | 물리 결합 약함 | UCE-002 바람→ω 상관 0.37 | 관성·감쇠 파라미터 탐색과 반사실 대조 |

F-001(같은 프로세스 복구 한정)은 Genesis 편집 왕복 경로에 한해 별도 프로세스 replay로 해소. 다른 경로는 미해소.
| F-G0-06 | 재현성 결함(수정됨) | 체크포인트 메타에 시각 포함 manifest 해시가 들어가 재실행마다 파일 해시가 달라짐 | 시간 무관 content_hash 도입, 두 번 실행 바이트 동일 확인 |
| F-G1P-01 | 채점기 설계 오류(잠금 전 수정) | V2 인과 점수가 모든 요구 매체의 최솟값이라 합성 과제의 정상 해법이 0점 | 원리별·매체별 최대의 평균으로 변경 |
| F-G1P-02 | 참조 해법 조정 실패(수정) | 5개 참조 해법이 측정 불가능한 신호를 생성(순환 미완, 희소 타격, 축척 오류) | 조정 후 revision 레코드로 데이터화 |
| F-G1P-03 | 실행 관리 | 시퀀스 학습 진행을 오판해 첫 실행 중단(실제로는 정상 진행 중) | 로그 flush·배치 디코딩으로 재실행 |
| F-G1P-04 | 전이 실패 | seq-0001이 V2에서 null과 통계적으로 구별 안 됨 | 외부 모델 비교·큐레이션 증류 |
| F-G1P-05 | 가설 기각(장난감 규모) | LRT식 잠재 모듈이 우연 수준 | 대형 base·더 긴 학습에서 재검증 |
| F-G1P-06 | 가설 기각(장난감 규모) | Soft Thinking 무이득(확신 상태)·손해(불확실 상태) | 소프트 입력 학습 경로 검토 |
| F-G1P-07 | 평가 오염 위험 | keyword 기준선을 잠금 brief를 본 뒤 작성 | 성능 근거에서 제외, 오염 표기 |
| F-G1P-08 | 입력 제약 | seq 계획자가 brief를 96자로 절단 | 다음 모델에서 길이 확장 또는 KV 캐시 디코딩 |
| F-G1P-09 | 남은 보안 공백 | 데이터 큐레이션 승인은 문자열, 샌드박스는 같은 커널·seccomp 없음 | 서명 확장, VM/gVisor 검토 |
| F-G2-01 | 평가 오염 위험(차단됨) | 데이터 엔진 원리 문구가 잠금 V2 brief와 4-gram 중복 → leak_check가 생성 전 차단 | 문구 재작성, 라이브러리 자체 누출 테스트 추가 |
| F-G2-02 | 잠금 컴파일러 공백 | V2 compile_plan이 법칙 필수 입력 미연결을 검사하지 않아 실행기에서 KeyError | analyze 계층에서 ContractError로 정규화; V2.1에서 컴파일러 검사 추가 예정(V2 불변) |
| F-G2-03 | 작업 실수 | 코퍼스 빌드 재시작 직후 출력 폴더를 지워 경합 발생 | 작업 중지 후 깨끗이 재실행, 결과 검증 |
| F-G2-04 | 내보내기 순서 버그 | 큐레이션 0건일 때 빈 train.jsonl을 먼저 쓰고 거부 | 거부를 먼저 수행 |
| F-G2-05 | 데이터 접근 | MoMA CC0 데이터가 Git LFS라 이 환경에서 미수신, Hugging Face 접근 불가 | PC에서 git lfs / 승인 다운로드 |

## F-054 ARR-5: 15× capacity on Kaggle T4 is worse than ARR-4 (12-17)
- **What failed:** 7.2 M-parameter ARR-4 trained 30 epochs with val-epoch selection. Test 3.123 and OOD 2.667 vs
  ARR-4's 3.087 and 2.657. The prereg needed ≥ 2% better; 0 of 3 seeds passed. T3 repetition and copy criteria
  still held.
- **Cause (from the val curve):** overfitting after epoch 4–5 on 7,088 songs. Capacity is not the bottleneck at
  this data size.
- **Next:** more licence-clean data (full PDMX, all time signatures) before more capacity.
- **Record:** research/genesis/arr-2026-12-17/RESULTS-ARR5.md.

## F-055 INT-1: an LLM writing whole laws from hindsight experience is 4× below E1 A (12-17)
- **What failed:** Qwen2.5-0.5B with LoRA on 25,186 hindsight pairs scored 0.059 hits on dev_new; the bar was 0.279. E1 A scored 0.229. One SOAR-style self-improvement round on training prompts gave 0.053, so no gain.
- **What worked:** all hits were new laws; retrieval of training laws scored 0. Two combinations were reached that no E1 arm ever reached.
- **Cause (reading):** the syntax was learned (parse 0.95), but not the attribute-to-dynamics mapping. Relabelling only onto training combinations adds no new pairings.
- **Next:** INT-3 (test-time hindsight on target worlds) and INT-2 (refinement); hybrid with E1's reranker as a candidate.
- **Record:** research/genesis/int1-2026-12-17/RESULTS-INT1.md.

## F-056 INT-2 (exploratory; the prereg final text was committed late): SOAR refinement adds +2.9 pp, below the preregistered +5 pp (12-18)
- **What failed:** SR 0.080 vs S 0.051 on dev_new (margin-5 p = 0.97). Descriptively, refinement is better at margin 0 (p = 0.012). Both arms stay far below E1 A (0.229).
- **What worked:** 8 combinations reached that neither E1 nor INT-1 ever reached. All hits are new laws.
- **Record problem:** the final prereg text was committed after the result (rename commit missed the edit). The decided values were already in the pushed kernel; disclosed in RESULTS-INT2.md.

## F-057 E1 final: neither learned component replaces A's search (12-18)
- **What failed:** on E1-final (114 combinations × 3 training seeds × 5 searches), B − A = −7.5 pp and C − B = −0.8 pp. GO rules 1–4 fail.
- **Strict30 regression:** A − B is 19.1 pp and A − C is 22.2 pp, both far beyond the 5 pp limit.
- **Cost:** passes, measured uncontended. Medians: A 6.22 s, B 0.83 s, C 0.88 s.
- **Verdict (5.4):** no promotion; section 7 cause analysis applies.
- **Record:** research/genesis/e1-2026-12-17/RESULTS-E1.md.

## F-058 INT-3: test-time training on own relabelled pool adds nothing over lookup (12-18)
- **Primary:** TP − P = +0.2 pp (bar +3 pp), p = 1.
- **Arm results:** P 0.352 and TP 0.354, mostly from lookup in the world's shared pool (163 of 186 hits); S 0.061.
- **Exposure:** dev_new targets are exposed through a shared pool of about 5,000 executions per world. This is not a same-condition comparison with E1 A, INT-1 or INT-2.
- **Record:** research/genesis/int3-2026-12-17/RESULTS-INT3.md.

## F-059 P2 stage 1 (exploratory): residual term + distillation (R) loses to constants-only CMA-ES (12-18)
- **What failed:** on the 48 dev_new targets missed by E1-A/INT-1/INT-2 (300 search sims, 3 seeds), R hit 25 targets vs K (near-miss constants only) 43, A+K 34, Rrand 23, A+ 16, A(v4) 13. R − max = −18; PREREG-P2S1 §6 No-go (R ≤ max + 2). Distillation re-confirmed 6/6 in 17/43 R hits (39.5% < 50%); 16 of 17 distillates are deeper than the v3 grammar, 0/17 keep 6/6 under ±1% perturbation.
- **Novelty:** 9 targets have distillates that pass the 3 gates formally, but they are non-sparse (median 25 terms, ~1.1 kbit MDL) and all 9 targets were also hit by K. R is not distinguishable from random-term Rrand (+2 targets, p = 0.41). Taxonomy: (i) 43, (ii) 0, (iii) 0. A(v4): 0 hits use gauss/step.
- **Reading:** the bottleneck on these targets is constants on near-miss laws, not new terms. But K hits are boundary hits (76% margin < 0.02; perturbation 4/4 in 15%).
- **Next:** P2 closed; no S_inv-explore. Any confirmatory prereg should test K vs E1 A on S_new with robust hits as a primary metric.
- **Record:** research/genesis/p2-2026-12-18/RESULTS-P2S1.md (research/p2-stage1-2026-12-18 e37ec5a; copy here).

## F-060 KC1 (confirmatory): K's advantage over E1 A on robust hits is not confirmed on S_new (12-18)
- **What failed:** on S_new 18 × 10 seeds (300 search sims, opened once), robust hits (±1% constant perturbation 4/4) were K 15/180 vs A 2/180. Per-target difference +0.072, one-sided p = 0.063 ≥ 0.05; the preregistered primary is not confirmed. 14 of 18 targets had no robust hit in either arm.
- **What worked:** raw hits K 84 vs A 7 (Holm secondary, p = 8e-5) at about 1/25 of A's CPU. LK (single nearest start) raw 109, KR (margin-padded objective) robust 18 / 7 targets (vs K p = 0.33).
- **Reuse tried:** scipy least_squares (TRF, finite differences; the LM family used by Operon/memetic GP) as an external optimiser arm: raw 56, robust 0; 73% stopped on xtol. No basis for adopting Operon/PySR-style optimisers on this black-box hinge.
- **Reading:** K hits stay boundary hits (54/84 margin < 0.02). An attribute margin of 0.02 does not imply robustness to ±1% constants (KR: 17/56). All hits are constant optimisation of existing structures or combinations; invention 0 by construction.
- **Next:** S_new is spent. Any further confirmation goes to S_ext (sealed 48, sha a99cd226…). Robust optimisation (perturbation inside the objective) only after an external survey.
- **Record:** research/genesis/kc1-2026-12-18/RESULTS-KC1.md (research/k-confirm-2026-12-18 d8c6c98; copy here).

## F-061 Lp-Adaptation Python port (lucaswo/Lp-adaption e31b306, MIT) fails isolated validation (12-18)
- **What failed:** it does not reproduce the published Storn 2-D result: 0/10 seeds leave the thin arm (centre ≈ (2.7, 0)). Published centre is (7.45, −0.62), volume 100.8.
  - The multi-stage hit-probability schedule crashes (IndexError). p > 100 (cube) crashes (TypeError).
  - The first stage ignores pVec[0]: it always targets 1/e.
  - The reported `lastMu` is a scalar (`np.mean` without an axis). `xAcc` returns `cntAcc`.
  - Import sets `warnings.filterwarnings('error')` process-wide. `import sklearn` is undeclared. Options are passed to `eval`.
  - No network, file writes, pickle or exec.
- **What worked:** a reference re-implementation of the same update rules (`scripts/laws/r12_lp.py::lp_ref`, experiment-only) reproduces Storn: 10/10 seeds reach the large rectangle, centre (7.47, 0.01), volume +5% at P = 0.35.
  - In our regime (245 evaluations from a boundary start), both the port and the reference move the centre only a little (validation T5).
- **Not done:** no line-level parity with the MATLAB original (no LICENSE; not downloaded). No upstream report (external send not approved).
- **Record:** research/genesis/robust-2026-12-18/VALIDATION-LP.md. The port is not integrated anywhere. Only its URL and sha are recorded.

## F-062 R12 (EXPLORATORY, dev P2-S1 48 × 10 seeds): robust second stages beat K but not KR (12-18)
- **What failed:** neither intersection-union test passed. Robust hits per 480: K 58, KR 74, KM 72, KW 85, KDC 81, KDC-rand 63.
  - KW > K: +0.056, exploratory p = 0.0008. KW > KR: +0.023, p = 0.12.
  - KDC > K: +0.048, p = 0.009. KDC > KR: +0.015, p = 0.21.
  - The sampled-perturbation objective (KW) and design centring (KDC) show no advantage over output-margin padding (KR).
- **What worked (exploratory):** KDC > KDC-rand (Holm secondary, p = 0.012). The KDC volume estimate V̂/Jⁿ predicts robustness (Spearman 0.60; robust 2% when < 1 vs 25% when ≥ 1).
  - Most of the gain comes from reporting the distribution mean or centre. KW mean-reported rows are 37.6% robust; KW "all sampled perturbations passed" rows are 6.1% (overfit to the sample). KM (mean only) gives 72.
- **Reading:** stiffness sits in A and decay constants (single ±1% fail 52% / 47% vs free 14%). 15% of non-robust laws fail only through interactions.
  - Targets: FOUND 35, NEAR (not found, cannot be excluded) 5, STIFF-LOCAL (local non-existence evidence: every measured hit has an axis section narrower than the ±1% box; 95% upper bound 3/N = 0.07–0.10 for three targets) 5, NOHIT 3.
  - The dev set is reused and easier than S_new (KC1: 14/18 targets without robust hits). Every gain is exploratory.
- **Cost:** pilot 0.309 + main 0.603 CPU-h (Rust included). Robust hit per CPU is cheapest for K (4.3 s vs 5.6–8.9 s).
- **Next:** confirmation needs a new sealed set (S_ext v1 is allocated to INV-P/I1; generation rule needs approval). The first candidate hypothesis is "mean/centre reporting > K", not "KW/KDC > KR". The ±1% criterion is unchanged.
- **Record:** research/genesis/robust-2026-12-18/RESULTS-R12.md (+ PLAN-R12.md, run tree research/robust-r12-2026-12-18).
