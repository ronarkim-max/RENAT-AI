# 실험 기록

| ID | 입력·실행 | 확인한 결과 | 한계/다음 |
| --- | --- | --- | --- |
| RI-001-A | 내부 합성 fixture, 디스크 저장 후 같은 프로세스 읽기 | 15개 통과, 기존 결과 S08 | 중단·별도 프로세스 시험 아님 |
| RI-001-B | 동일 fixture, Windows Node, 메모리 재실행 | 15개 통과, 모델 호출 0 | 실제 모델·호스트 미사용 |
| RI-002-A | 기존 지정 노트 네 개, Windows Node | 자체 시험 11개 통과, 두 읽기 결과 동일 | 고정 노트 읽기만, 모델 미사용 |
| G3-PC-01 (12-04~05) | 사용자 PC 실행기, llama.cpp CUDA b12977, Bolt 74B-A9B IQ2_XXS·Qwen3.5-4B Q4_K_M | 해시 공식 일치. Qwen4B tg 65 tok/s. Bolt 전 expert CPU tg128 9.5±0.6, 서버 decode 중앙 6.25. NVMe 순차 3,374 MiB/s | TTFT·피크 RAM·페이지 폴트 미측정. [원본](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/lce-01/research/genesis/g3/evidence-2026-12-05) |
| BV2-LOCAL-01 (12-05) | 잠금 Creative Bench V2(grader 8030a273), openai planner, PC | Bolt no-think 0.1706(유효 25%), Qwen4B thinking 0.067(유효 11%), null 0.298 | 조건 불일치로 모델 비교 아님. A~F 조건 분리 미실행 |
| LCE-001-AI-v0 (12-05) | holdout v0(44adced), synth v0~v3, Qwen4B CPU | 첫 과제 실패(하네스 결함 3개 수정), v3 둘째 과제 중 OOM 종료. 통과 0 | 나머지 과제·Bolt 미측정. [원본](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/lce-01/research/genesis/lce/lce001-runs-2026-12-05) |
| LCE-E2E-01 (12-05) | `claude/lce-01-draft2` table_link ↔ Table core-vertical-01 | 제안·격리 검증·사람 승인·편집·재열기·Undo 통과 | 모듈 소스는 외부 개발 모델 작성 — RENAT 합성 능력 아님 |
| BV2-COND-01 (12-09) | 잠금 Bench V2, Qwen4B PC GPU, 조건 A/B/D/E/DE/AD/schema-off | B 0.018 → D(일반 규칙 2문장) 0.134, schema-off 0, 수리 저효율, thinking은 토큰 예산으로 판정 불가 | 전 조건 null 0.298 미만. [기록](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/g3/bench-v2-conditions-2026-12-09) |
| LCE-001-AI-v0-b (12-09) | holdout v0(개발 세트), synth-v3.1, Qwen4B CPU | **RENAT 합성 독립 통과 1/5**(shapely), lorenz는 숨김 검사에서 오류 검출 | 재현성 낮음(재실행 실패). [기록](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/lce/lce001-runs-2026-12-09) |
| LCE-COMPAT-01 (12-09) | genesis/integration-01 ↔ Table d38264b, Linux | 계약 바이트 동일, conformance·digest 일치, E2E 통과 | Windows/WSL2 미검증 |

원본 식별자는 [출처 목록](source-register.md) 참조. 다음 결과는 날짜, 커밋, 버전, 명령, 입력/출력 지문, 실측과 누락을 남긴다.
| LCE-001-AI-v1 (12-10) | holdout v1(사전등록 d486e68, 참조 해법은 저장소 밖), synth-v3.2, Qwen4B CPU | 독립 통과 1/5(wavelet_energy, 첫 시도). rule30은 creative-ready였지만 숨김 0/2 | v1은 기준선으로 소진. 하네스 v4는 v0에서만 비교하고, 다음 독립 판정은 v2 |
| FC-T1-R1 (12-10) | Qwen3.5-4B QLoRA r=8(6 GB PC, 최고 3.98 GB), 자체 검증 데이터 34행, 사전등록 | 잠금 V2 D +0.007 [−0.048, 0.064] 미입증, 보류 개발 0.133→0, 망각 없음(92.5→95%) | 후보 기각. 원인: 수율 낮고 가족 편중 → 표면 배선 암기. 다음: 절차적 커리큘럼(T1b) |
| FC-T1b (12-10) | 커리큘럼(규칙 생성기+오라클) 400행 QLoRA, 5.0 h, 4.09 GB | 보류 개발 0.053→0.151(유효 11→31%, CI [−0.014, 0.223]), 잠금 V2 D 미입증, 망각 −2.5%p(기준 내) | 승격 안 함. T1c(나머지 400행으로 이어 학습) 진행 |
| TC-QD-01 (12-10) | MAP-Elites vs 무작위 vs 구조 변이 MAP-Elites, 평가 1,000회 ×3 seed | 커버리지 34/52/50 (64칸 중), 원리 조합 다양성 11.3/8.0/16.0 | 미적 가치 미측정. 블라인드 짝비교 페이지 준비(키 봉인) |
| FC-T2 (12-11) | T1c에서 이어서 의도 우선 탐색 120쌍 ORPO(λ=0.2, 15 step, 3.1 h, 4.27 GB) | 선호 로그 오즈 차이 불변, 유효 시 속성 보류 +0.16/잠금 −0.15(둘 다 구간에 0 포함), 망각 82.5% | 기각. 다음: 자기증류 리플레이로 망각 억제(T1e) |
| TC-LIB-01 (12-11) | 통과 법칙 874개에서 패턴 8개 추출 → 생성 원시 요소. 추출/무작위 매크로/기존 생성기 비교 | 5k 예산: 칸 기준 충족(5/5), 재현 기준 실패(4/10). 15k: 이륙 중앙값 8,300→4,600(p=0.0076) | 속도 개선으로 채택. 무작위 매크로는 효과 없음 |
| TC-LIB-02 (12-11) | 계층 추출(알려진 패턴=원자) L0+L1 대 L0, seed 400–419 | 이륙 중앙값 5,800→3,400, p=0.021 | 추출 누적 확인. 단순 재추출은 포화(7/8 동일) |
| FC-T1e (12-11) | T1b에서 이어 커리큘럼 400 + 자기증류 리플레이 160행, 5.4 h | 망각 v1 100% / v2 95.8%(기반 이상), 잠금 D 0.105(T1b 0.109 미만) | 리플레이가 학습을 상쇄. 보류·B 조건 품질은 가장 좋음(참고) |
| FC-T3 (12-11) | 기반에서 분리 어댑터, 검증된 발명 법칙 400행, 2.6 h | 문법 0→100%, 오라클 통과 0→13.3%(8/60), 통과 시 범주 일치 0.83, 품질 0.74(모든 탐색 기준선 이상), 복제 0, 망각 v2 −1.7%p | 사전등록 기준 충족(개발 신호). 순환 2단계(씨앗 탐색) 진행 |
| FC-ROUTE (12-11) | T1c·T3 어댑터를 한 서버에 올리고 요청별 배율로 라우팅 | 경로별 단독 결과와 완전히 같음. 둘 다 켜면 법칙 13→0%, D 0.191→0.124 | 분리 + 라우팅 채택. 병합 간섭 줄이기가 다음 |
| EVAL-REPEAT (12-11) | 잠금 V2 D를 같은 모델로 6회 | greedy라 결과가 거의 같음(T1c 6/6 0.191) | 반복 측정 중단. 사례 수 확대가 필요 |
| TC-LIB-03 (12-11) | 기능 중복, 틈새 편향, L2 포화, 고차 연산자 | 중복 0, 좁힘 없음, L2 −11%(p=0.12, 포화), 고차 연산자 효과 없음 | 닫힌 문법 안의 조합은 공간을 넓히지 않음 |
| TC-OPS-01 (12-11) | 의미가 새로운 단항 연산 4개의 경험적 선택 | frac: 조합 +39%, 새 조합 143, 칸 25.5→33(p=0.006); sign: 새로움 꼬리 2.26→2.61 | frac·sign 채택, gauss·step 기각 |
| TC-ART-01 (12-11) | 발명 법칙 3개 연쇄로 만든 60초 시청각 작품, Table 엔진 + AGENT_API만 사용 | 실패 노드 0, −16 LUFS, 제안 모듈 격리 적합성 2/2 통과, 잡음 대조와 지표 비교 | 블라인드 청취 대기(키 봉인) |
| ABS-STITCH (12-12) | Stitch(MIT) 대 자체 L0 추출기, 20쌍 | 이륙 3,600 대 5,800(p=0.001), 칸 차이 없음 | Stitch 채택 |
| ABS-MICRO (12-12) | Hullyeah식 int8 점수기(1,248 B) 사전 거르기, 20쌍 | 이륙 16.5→12.5 s(p=0.0007), 평가 −43% | 채택. v3에서는 다른 요소와 겹쳐 선택 사항 |
| ENG-BRIDGE (12-12) | law-sim 다리 v2(구동 신호 1회 등록, hex f64) | 결과 비트 단위 동일, 탐색 56.9→29.9 s | 채택 |
| T3V3 (12-12) | frac·sign 문법 내재화 | 통과 0.60(기반 0), 망각 −0.8%p, 34/36이 v3 전용 연산 사용; 범주 일치 0.35, 수정 회복 0 | 기준 충족. 목표 정렬은 T3v3b로 |
| T3V3-SEED (12-12) | T3v3 제안으로 v3 탐색 씨앗 | 이륙 1,400→600(p=0.003) | 채택 |
| SYS-V3 (12-12) | Stitch + 점수기 + 씨앗 통합 대 기존 생성기 | 이륙 1,400→400(p=1e-4), 3.1→1.8 s, 칸 증가 | 채택. 최소 구성은 Stitch + 씨앗 |
| TYPED-T (12-12) | 실패 계획의 배선을 타입 열거 JSON으로 재질의 | 기반 유효 5→13/36(p=0.008), T1c 9→14 | 채택. T2 기각, Tc 측정 대기 |
| CPS-C/C2 (12-12) | 간결 계획 표기 영점 사용 | 0/36(D 5/36), 토큰 −38% | 기각. T1b-CPS 학습 등록 |
| OBS-G (12-12) | Table digest 대 전체 관측, 편집 16개 | 12/16 대 16/16, 토큰 −80% | 기각(타입 누락). G2 대기 |
| T3V3-RFT (12-12) | T=0.8 자기 제안 거절 샘플링 | 통과 63/400, 정확 일치 1 | 기각. T3v3b(학습량) 등록 |
| A2-PILOT (12-12) | Sound-grounded self-critique, 3 rounds: A / B / C-renat / C-claude | B objective 0.870→0.884. C-claude r1–r3 all valid; r3 makes the drone LFO cycle once per 60 s and adds stereo send. C-renat r1 rejected (invented param); r2 typed and valid but went louder, 1.4 dB range, mono (objective 0.87→0.36) | In progress. Decision by blind listening only (user) |
| NEURAL-9B (12-12) | Qwen3.5-9B base vs 4B base/best, local only | T: 9B 0.283 vs T1c 0.271 (+0.013 [−.14,.16]); vs 4B base +0.099 [.03,.17]; law-invention 0 for both bases (T3v3 0.60); 9B server 14.6 tok/s | Not adopted (pre-registered rule). T3v3b restored. Next: 9B QLoRA smoke (3977) |
| QUANT-PARETO (12-12) | Own imatrix quants vs official Q4 (same-day paired, D) | Q3_K_M 2.35 GB +0.071 [.018,.138]; Q2_K −0.078; ppl-dev cannot discriminate | Q3_K_M is the default candidate (no automatic switch; check F-028 first) |
| T3v3b (12-13) | +800 rows on T3v3 | pass 0.85 (p=.004), overall category +0.167 [.078,.256], forgetting fine; distinct passing 11→6 | Pre-registered rule met (alignment). Diversity collapsed; stop same-format 4B SFT |
| 9B-QLoRA smoke (12-13) | 16 seqs on 6 GB | VRAM peak 8.0 GB (shared-memory spill), ~90 s/seq, ~20 h/epoch | Rejected on this GPU; 9B used as teacher |
| S-PERCEPT (12-13) | 36 synthetic clips | 4B text .630 < rule .667; 9B text .667; 9B image pitch .97 but mean .611; digest+image .681 (fusion lost pitch); section undetected | Vision rule not met. Next: typed trend harness + direct audio encoders |
| F-028 fused-LoRA (12-13) | Fused adapter on our Q3/Q4 | Loads (400 tensors), but law 0/60, same as base; t1c-fused DT .247 vs Q3 base .197 | Resolved: Q8+fused 0.867/15 (conversion correct); Q3/Q4 0 is low-bit attention quantization; MIX8 being measured |
| DIST-T (12-13) | 9B+T teacher vs 4B+T control → T1c student | Pre-registered; sampling 4020–4029 | Waiting |
