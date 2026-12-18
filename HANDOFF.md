# HANDOFF — RENAT AI Genesis (2026-12-09)

새 에이전트는 이 문서 → [AGENTS.md](AGENTS.md) → [NEXT.md](NEXT.md) 순서로 읽고, 작업과 관련된 상세 문서만 찾아 읽는다. GitHub가 단일 정보 원본이다. 여기 적힌 SHA·수치는 2026-12-09에 직접 확인한 것이며, 시작 전에 `git ls-remote`로 최신 상태를 다시 확인한다.

증거 표기: **실측**(실행해 관찰) · **시험**(자동 시험 통과) · **보고**(다른 에이전트 문서에만 있음, 이번에 재확인 안 함) · **미측정/미구현**.

## 1. 한 줄 상태 (2026-12-09 23:40 갱신)
**현재 작업 브랜치는 `genesis/integration-01`**이다. 두 AI 갈래를 통합했고, 공통 계약은 Table 최신본과 바이트 동일, RENAT AI↔Table 종단 시험 통과(Linux)다. Bolt 74B는 이 PC에서 실측 6–9.5 tok/s다. **RENAT 합성 L2 독립 통과 1건/5과제**(개발 세트 v0, Qwen 4B, 재현성 낮음). Creative Bench V2는 모든 조건에서 null 기준선(0.298) 미만이다. 최선은 Qwen4B + 일반 규칙 2문장으로 0.134다.

## 2. 브랜치 (RENAT-AI, private)
| 브랜치 | SHA | 내용 | 상태 |
|---|---|---|---|
| `main` | 223359e | 설계 문서만(코드 없음). 이 인수인계 브랜치의 기준 | 사용자 승인 없이 병합 금지 |
| **`genesis/integration-01`** | **최신(아래 §10)** | lce-01 + lce-01-draft2 통합. 계약 = Table d38264b 바이트 동일 사본(33파일, Apache-2.0 범위 한정). ro-root 샌드박스, synth-v3.1, Bench V2 조건 스위치 | 시험 76 + Table E2E 통과(Linux) |
| `genesis/lce-01` | **7ecfbeb** | Genesis 전체 코드 + LCE `01-draft.1` + **L2 합성 루프(synth-v3)** + 사전등록 holdout + G3/LCE-001 원본 증거 | 시험 70/70, `lce-check` 4/4 (실측 12-09) |
| `claude/lce-01-draft2` | 8782362 | 다른 Claude 세션. 765988b에서 분기. LCE `01-draft.2`(JCS) 동기화, `genesis/table_link.py`, Table 종단 실행(E2E) 증거 | 시험 70/70(1 skip: Table 체크아웃 필요), `lce-check` 4/4 (실측 12-09). **L2 커밋(44adced 이후) 없음** |
| `genesis/g0`·`g1-prep`·`g2-lowend`·`g3-pc` | 30f1484·d456b90·984887d·3072647 | 단계별 이력 | 보존용, 이후 커밋은 lce-01에 포함 |
| `codex/ai-native-v2-design` | a2f1170 | PR #1로 main 병합됨 | 종료 |
| `renat-0.1`·`renat-0.1-cwi` | — | 폐기된 구현 | 병합 금지(Clean Start) |

두 갈래 시험 병합 결과(로컬, 푸시 안 함): 충돌은 `contracts/lce-01/UPSTREAM.json` 하나. 단, 공통 계약은 Table 사본과 해시가 같아야 하므로 자동 병합 결과를 그대로 쓰면 안 된다(§6-1).

## 3. Table V2 (`ronarkim-max/Renat-table-v2`, public)
| 브랜치 | SHA | 의미 |
|---|---|---|
| `main` | 2b54b8e | 설계 문서(P0~P5, ACS, AQB, LCE) |
| `claude/v2-runtime-02` | 6b8719e | 최신 Table 런타임(WebGPU 등). `contracts/lce-01` = 01-draft.2 + Apache-2.0 `LICENSE`/`NOTICE` + RFC 8785 벡터 |
| `claude/v2-core-vertical-01` | f730760 | 첫 런타임. RENAT AI `claude/lce-01-draft2`의 계약 사본과 **파일 해시 완전 일치**(실측 12-09) |
| `contracts/lce-01-draft1` | ee76fc7 | Table PR #5(draft, open). 01-draft.1 — **draft.2로 대체됨** |

계약 사본 비교(실측 12-09, UPSTREAM.json 제외 파일 해시):
- AI `claude/lce-01-draft2` = Table `v2-core-vertical-01`. Table `v2-runtime-02`는 그보다 앞선다(LICENSE·NOTICE·JCS 벡터·`test_jcs.py`, fixture rights=Apache-2.0로 재봉인).
- **AI `genesis/lce-01`의 실패 메시지 관측값 개선(8d2a483, `_summary`)은 draft.2 계열 어디에도 없다.** synth-v3의 수리 피드백이 이 기능에 의존한다.
- Table 쪽 런타임 실행·격리·digest 일치는 Table `docs/IMPLEMENTATION_STATUS.md`(runtime-02)의 **보고**다. Table 실행은 Linux 컨테이너 기준이며 사용자 PC(Windows) 실행은 그 문서에서도 미실행으로 적혀 있다. WSL2 격리 검증은 **보고**만 있고 이번에 재확인하지 않았다.

## 4. 완료하고 검증한 것 (증거 위치는 `genesis/lce-01`)
- **Genesis 4계층 코드**(G0~G2): IR·실행기·법칙·잠금 평가(Creative Bench V2 grader 8030a273)·경험 레지스트리·Ed25519 승인·namespace 샌드박스·Studio·UCR 0.1. 시험.
- **LCE Module Protocol RENAT AI 측**: manifest 봉인·검증·격리 세션·IR `module` 노드(잠금 grader 파일 밖 `genesis/modnode.py`)·공유 conformance 도구. 시험. 오버헤드 실측: 세션 약 105 ms 중 numpy import 약 60 ms, 스키마 캐시 17→0.8 ms, 20만 샘플 546→189 ms(.npy handle). [기록](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/lce-01/research/genesis/lce/LCE-gap-2026-12-05.md)
- **L2 합성 루프 `genesis/synth.py` (synth-v3)**: 라이브러리 wheel sha256 lock → 샌드박스 API introspection → 모델 JSON → 봉인·격리 self-test → 오류 기반 수리(최대 3회) → IR 삽입·노브·undo 재생 검사 → 경험 기록. AI 생성 코드는 OS 격리 없이는 실행 거부(시험).
- **LCE-001 AI holdout v0** 사전등록(44adced, 5과제: networkx·scipy.signal·shapely·Lorenz RK4·Gillespie) + 숨김 검사기. 개발자 작성 참조 해법 5개가 전 검사 통과(채점기 검증용, **RENAT 성과 아님**, `research/genesis/lce/holdout-grader-validation/`).
- **PC 실측** ([G3 상태](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/lce-01/research/genesis/g3/G3-pc-status-2026-12-05.md), 원본 `research/genesis/g3/evidence-2026-12-05/`):
  - 모델 해시 공식 일치: Bolt 74B-A9B IQ2_XXS 24GB GGUF `91d63363…af75`, Qwen3.5-4B Q4_K_M `217002fa…9c14`.
  - NVMe: 순차 3,374 MiB/s, 무작위 256K 2,933 MiB/s(캐시 우회).
  - Qwen4B GPU: pp512 269 tok/s, tg128 65 tok/s.
  - Bolt 74B llama-bench: 전 expert CPU(`-ncmoe 99`) tg128 9.5±0.6, pp256 13.1. `-ncmoe 88/80/72/64` → 9.7/6.3/5.6/5.0, `-ncmoe 44` CUDA OOM.
  - Bolt 서버: 한국어 대화 8.2 tok/s. Bench V2 실행 중 요청 37건 decode 중앙 6.25 tok/s(p10 4.9, p90 8.3), prefill 중앙 3.1 tok/s.
  - Bolt thinking은 `--reasoning-budget 0`으로 꺼지지 않는다. 모델 카드대로 `chat_template_kwargs.enable_thinking=false`가 필요하고 backends·`bench --no-think`에 반영했다.
- **Creative Bench V2 (잠금 grader, PC, openai planner)**:
  - Bolt no-think: **0.1706**, 유효 25%, 유효 계획만의 평균 0.68, 57분 동안 36/36 실행.
  - Qwen4B thinking 켜짐: **0.067**, 유효 11%.
  - 무효 원인: 잠금 컴파일러가 미연결 law 입력을 KeyError로 처리하는 알려진 결함(Bolt 11건), 잘못된·중복 id, 경로 오류.
  - thinking 조건이 달라 **모델 비교가 아니다.**

## 5. 미완료·실패·남은 문제
- **L2 통과 0건.**
  - Qwen4B(컨테이너 CPU 4.3 tok/s)로 첫 과제만 측정, 실패 3/3.
  - 하네스 결함 3개(v0 프롬프트의 잘못된 주석, v1 self-test 형식, v2 실패 메시지 관측값 없음)를 수정해 v3까지 갔다. 과제 비특이적 수정이며 숨김 검사는 그대로다.
  - v3 실행은 둘째 과제 도중 컨테이너 llama-server가 메모리 cgroup OOM으로 종료되었다(4슬롯×16k ctx, RSS 6.2 GB). 나머지 4과제와 Bolt는 미측정.
  - 원본은 `research/genesis/lce/lce001-runs-2026-12-05/`.
- **holdout v0는 이제 개발/진단용**이다. 참조 해법과 숨김 검사가 같은 저장소에 있으므로, 독립 판정에는 새 holdout v1을 사전등록해야 한다.
- **Qwen4B Bench V2 조건 분리(A thinking / B no-think / C 문법 제약 / D 개선 하네스 / E 실행 피드백 / F 규칙 기준선) 미실행.**
- **Bolt 메커니즘 미측정**: RSS, 페이지 폴트, expert 접근 패턴, 장시간 유지, 컨텍스트별 KV, TTFT, 피크 RAM. 9.5 tok/s는 llama-bench 합성 토큰 기준이라 낙관적일 수 있다(실사용 decode 6.25).
- **PC에서 AI 생성 코드 실행 경로 없음**: Windows에 OS 격리가 없다. Cowork VM은 호출 종료 시 백그라운드 프로세스가 종료되어 장시간 루프에 쓸 수 없다(실측). Table이 보고한 WSL2 격리 재사용 여부는 미확인.
- **Edge0**: Windows zip 0.3.1을 받아 풀었다. GPU 실행은 CUDA Toolkit 13이 필요하다는 기존 조사뿐이고 실행은 미측정이다. 관리자 설치 전 필요성 검증부터 해야 한다.
- Vulkan 빌드는 받아 두었지만 실행 미측정. Turing 최적 빌드 플래그(`-DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" -DGGML_CUDA_FORCE_MMQ=ON`)도 미시험.
- 잠금 컴파일러의 미연결 입력 KeyError → V2.1 후보. 잠금 평가 수정은 별도 승인·재잠금 절차가 필요하다.
- 실패한 접근(기록 유지): 작은 자체 transformer(seq) Bench V2 0.327, 확장 중단. 자기수정 이득 미미. keyword/studio_planner 점수 0.78/0.81은 평가 내용을 알고 쓴 규칙이라 오염된 값.

## 6. 다음 작업 (순서·완료 기준)
1. **AI 브랜치 통합**: `genesis/lce-01`에서 새 브랜치를 만들고 `claude/lce-01-draft2`를 병합한다. `contracts/lce-01`은 Table `claude/v2-runtime-02` 사본으로 맞추고 UPSTREAM.json을 그 SHA로 고정한다. `_summary` 관측값 개선은 Table 계약 쪽 PR로 제안해 양쪽 동일 파일로 반영한다.
   - 완료 기준: 전체 시험과 `python -m genesis lce-check` 통과, `TestSharedContractCopy` 통과, synth 시험 통과.
2. **격리된 추론·실행 환경**: Table의 WSL2 격리 스크립트를 확인하고, WSL2 안에서 `python -m genesis probe-sandbox`와 탈출 시험을 돌린다. GPU 서버는 Windows llama.cpp 그대로 두고 WSL2에서 접속 가능한지 확인한다.
   - 완료 기준: strong 격리 실측, 무격리 시 AI 생성 코드 거부 유지. 새 관리자 권한이나 보안 설정 변경이 필요하면 사용자 승인으로 분리한다.
3. **L2 재개**: OOM을 막기 위해 `-np 1`과 작은 ctx로 서버를 띄운다. synth-v3를 고정하고 holdout v0 남은 4과제를 Qwen4B와 Bolt 74B로 같은 조건에서 측정한다. 그 뒤 holdout v1을 사전등록한다.
   - 완료 기준: 5과제×2모델 결과 jsonl(시간·토큰·실패) 기록. 성공은 RENAT 합성(모델 생성)으로만 집계한다.
4. **Bench V2 조건 분리 A~F**(잠금 grader 불변): 형식 오류율, 유효 계획률, 유효 계획 품질, 실행 성공률을 따로 보고한다.
5. **Bolt 메커니즘 실측**과 AI·음향/영상 동시 실행 측정(Table 개발자와 같은 조건).
6. 검증된 성공·실패 궤적이 쌓인 뒤에만 SFT/QLoRA 증류를 검토한다(권리 확인 필수). LoRA 파일 생성 자체를 성과로 보고하지 않는다.

## 7. 실행 환경
- **클라우드 컨테이너는 휘발성**이다. llama.cpp CPU 빌드, Qwen 모델 사본, task env(`var/synth/envs`)는 세션 종료 시 사라질 수 있고 Git에 없다.
- **사용자 PC**:
  - 작업 실행기 `C:\Users\User\AI-Work\renat-pc\runner.ps1`(v3, 허용 목록 JSON 작업 큐, `jobs/`→`results/`) + `start-runner.bat`. 원본은 `genesis/lce-01:scripts/pc/runner.ps1`.
  - 도구 `tools\llama`(CUDA b12977), `tools\llama-vulkan`, `tools\diskspd`, Edge0 0.3.1.
  - 모델 `D:\renat-models\{bolt74b,qwen4b}`. PC 내 `renat-ai\` 사본은 091f0fb 기준(`--no-think` 포함).
  - 실행기 마지막 heartbeat는 2026-12-06 01:14다. 현재 실행 여부와 llama-server 상주 여부는 **미확인**.
- 데스크톱 조작은 agent-desktop을 먼저 쓴다(사용자 지시). 사용자의 다른 터미널(yt-dlp 등)은 건드리지 않는다.
- 승인 범위는 [PC-APPROVAL](research/genesis/PC-APPROVAL.md)에 있다. 무료 다운로드·설치·로컬 실행은 승인되어 있다. 관리자 설치, 유료 자원, 새 라이선스, 보안 정책 변경, main 병합은 제외다.

## 8. 사용자 결정이 필요한 것
- Edge0용 CUDA Toolkit 13 관리자 설치(필요성 검증 후).
- 라이선스 정렬: Table `contracts/lce-01`의 Apache-2.0(Table runtime-02에 적용, **보고**)을 RENAT AI 사본에도 같은 범위로 적용할지. 이 범위 밖의 RENAT AI 코드·연구·데이터·가중치에는 오픈 라이선스를 부여하지 않는다.
- AI 브랜치·Table PR #5(대체됨) 정리, main 병합 여부.

## 9. 상세 문서
설계: [GENESIS](GENESIS.md) · [ROADMAP](ROADMAP.md)(P0~P5, G0~G6) · [LCE](CAPABILITY_SYNTHESIS.md) · [ACS](ADAPTIVE_CREATIVE_INTELLIGENCE.md) · [HARDWARE](HARDWARE.md) · [FC-02](research/development-plan/FRONTIER_EXECUTION.md). 기록: [실험](research/experiments.md) · [실패](research/failures.md) · [발견](research/findings.md) · [결정](research/decisions.md). Table: [IMPLEMENTATION_STATUS (runtime-02)](https://github.com/ronarkim-max/Renat-table-v2/blob/claude/v2-runtime-02/docs/IMPLEMENTATION_STATUS.md), [LCE 계약](https://github.com/ronarkim-max/Renat-table-v2/blob/main/docs/LIVE_CREATIVE_EXTENSIBILITY.md).

## 10. 2026-12-09 저녁 진행 (genesis/integration-01)
커밋: c8a1895 통합 → cac9556 샌드박스 → 21a08c1·(max-tokens) 벤치 조건 → eb17e17 조건 분석 → 8e81180 L2 결과. 상세 기록은 다음 세 곳이다.
- [통합·계약·샌드박스](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/lce/integration-2026-12-09)
- [Bench V2 조건 분리](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/g3/bench-v2-conditions-2026-12-09)
- [LCE-001 v3.1](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/lce/lce001-runs-2026-12-09)

**완료(실측):**
- **§6-1 통합 완료.**
  - 계약 사본은 Table `claude/v2-handoff-2026-12-09` d38264b와 바이트 동일하다(새 clone에서 확인).
  - `.gitattributes`에 `contracts/lce-01/** -text`를 두어 CRLF 벡터를 보존한다.
  - draft.1의 관측값 피드백은 공유 계약에 넣지 않고 `synth.py`(v3.1)로 옮겼다.
  - Table conformance-cli 통과, digest 일치. Genesis 샌드박스와 참조 호스트 digest는 비교 가능 4건 일치. `test_table_link` E2E 통과.
- **보안 결함 수정.** 기존 샌드박스에서 AI 생성 모듈이 저장소 전체(숨김 검사·참조 해법·잠금 평가)를 읽을 수 있었고, `/usr` 쓰기와 `/tmp` 실행도 됐다(적대적 시험으로 확인). Table과 같은 방식인 tmpfs 루트 + chroot + `env -i`로 바꿨고, 모듈 세션은 모듈·공유 호스트·task env만 본다. 탈출 시험 7종을 차단한다.
- **Bench V2 조건 분리**(Qwen4B, PC GPU, 잠금 grader 불변):

  | 조건 | 점수 | 유효 계획률 |
  |---|---|---|
  | B (thinking 끔) | 0.018 | 2.8% |
  | **D (+ 일반 규칙 2문장)** | **0.134** | **22%** |
  | E (+ 수리 2회, 비용 3배) | 0.043 | — |
  | D+E | 0.107 | — |
  | schema 끔 | **0** | — |
  | A+D (thinking 켬) | 0.021 | 절단 27건 |

  기존 실행도 모두 json_schema 제약이었다. 무효 계획은 JSON 형식 오류가 아니라 IR 의미 오류(포트·id·연결)이고, 12-05 보고의 "형식 오류"는 이 뜻으로 정정한다. thinking 효과는 max_tokens 1200 때문에 판정할 수 없다.
- **LCE-001 v0 (개발 세트), Qwen4B synth-v3.1 전 5과제**:
  - geom_buffer_area(shapely)가 **RENAT 합성 첫 독립 통과**다(숨김 검사 2/2, 재검증 2/2). 단 같은 과제 재실행은 실패했고, `vertices` 출력은 틀렸다(숨김 검사가 보지 않는 출력).
  - lorenz는 creative-ready였지만 숨김 검사에서 방정식 오류가 잡혔다. 나머지 3과제는 실패했다.
  - 과제당 12–17분, 거의 전부 모델 생성 시간이다(CPU 약 3.8 tok/s).
- **컨테이너 OOM 원인 확인**: llama.cpp b12977 기본 `--cache-ram 8192`. `--cache-ram 0`이면 RSS 3.7–4.1 GB로 안정. PC 서버 작업(320, 330)에도 반영했다.
- **Edge0 조사**(패키지 README·릴리스 노트):
  - 145B/120B CUDA 빌드는 아키텍처 `75;86;89;120`이므로 GTX 1660 SUPER를 지원한다. 드라이버도 CUDA 13 지원으로 충족한다(610.88, CUDA 13.3).
  - Toolkit 13이 필요한 이유는 `cublas64_13.dll` 하나뿐이다. PyPI `nvidia-cublas` 13.11.0.59에 win_amd64 wheel(382 MB)이 있어 **관리자 설치 없이 DLL을 확보할 가능성**이 있다. 미검증이다.
  - Windows에서 SSD expert 스트리밍은 macOS만 명시돼 있고, v0.2.0 노트에는 145B/120B에 GPU 16 GiB·RAM 20 GiB 이상이 적혀 있다. 6 GB VRAM으로는 실행 불가 가능성이 높다(미실측).
  - Edge0 35B는 CUDA 없이 CPU·Vulkan으로 실행된다.

**실패·주의:**
- PC 실행기가 장시간 실행 뒤 genesis 작업을 출력 없이 즉시 끝내는 상태가 됐다(304·305·306·307·310). 실행기 재시작으로 해소됐고, 원인은 미확인이다.
- 개발 에이전트가 L2 실행 1의 통과 모듈 작업 폴더를 실수로 지웠다. 레지스트리 사본으로 복구했고 해시 일치를 확인했다.
- 하네스 v4 후보: 프롬프트 skeleton의 예시 포트명(`x`, `y`)이 모델 출력에 새어 들어간다.

**진행 중 (PC 대기열):**
- 321: Bolt 74B 조건 D(no-think + rules)
- 331·332: Qwen4B thinking ±rules, max_tokens 4096

결과는 PC `renat-ai\var\pc\bv2-*.json`에 생기며, 회수해서 `bench-v2-conditions-2026-12-09/`에 추가한다.

**다음 우선순위 (갱신):**
1. 321·331·332를 회수하고, 같은 하네스(D)로 Bolt 대 Qwen을 비교한다.
2. Bench V2: 포트·id를 스키마 enum으로 강제하는 제약 디코딩을 별도 조건으로 측정한다(모델 지능과 분리해 보고).
3. holdout v1 사전등록(새 과제, 참조 해법은 저장소 밖). 그 뒤 Qwen·Bolt 같은 조건 L2를 실행한다. Bolt L2는 PC GPU가 필요하므로 WSL2 + 새 ro-root 샌드박스를 사용자 PC에서 실측한다(Table WSL2 방식 재사용, 새 권한 불필요 여부 확인).
4. Edge0: `nvidia-cublas` wheel로 cuBLAS DLL만 프로젝트 폴더에 두고 `edge0-infer info`부터 시험한다. 관리자 설치 없음. 모델 다운로드(수십 GB)는 VRAM 요구를 확인한 뒤에만 한다.
5. 하네스 v4: 예시 포트명 누출 제거, 약한 self-test 보강(관측 기반 특성 검사). holdout v1에서 v3.1과 비교한다.

## 11. 2026-12-10 새벽 진행 (genesis/integration-01)
**완료(실측):**
- **holdout v1(독립 세트) 사전등록 후 첫 실행**(d486e68 등록 → 6e4ad7b 결과). Qwen3.5-4B CPU, synth-v3.2, 조건은 v0와 같다.
  - 독립 통과 **1/5**: wavelet_energy(PyWavelets), 첫 시도, 3.8분, 숨김 3/3.
  - rule30_center는 creative-ready였지만 숨김 0/2로 오답이다. 자체 시험 통과는 정답성을 보장하지 않는다(v0의 lorenz와 같은 양상).
  - 나머지 3건(sympy Taylor, KS pluck, grid Dijkstra)은 실패했다.
  - 기록: [lce001-v1-runs-2026-12-10](https://github.com/ronarkim-max/RENAT-AI/tree/genesis/integration-01/research/genesis/lce/lce001-v1-runs-2026-12-10)
- **판단:** v1은 v3.2 기준선으로 한 번 썼다. 하네스를 고친 뒤 v1로 다시 재면 holdout을 개발에 쓰는 셈이다. 그래서 하네스 개선은 v0(개발 세트)에서만 비교하고, 다음 독립 판정에는 새 v2 세트를 사전등록해서 쓴다.
- **synth-v4**(78a562f): skeleton의 예시 포트명을 `IN_PORT`/`OUT_PORT` 자리표시자와 명시 규칙으로 바꿨다. 미선언 출력 오류 뒤에는 선언된 출력 포트 목록을 피드백에 붙인다. `x`/`y` 누출이 v0·v1에서 4회 관찰돼서 한 수정이다. 시험 77/77 통과. v0 개발 세트 실행 중이다.
- **PC 실행기**: Wait-Proc 폴링 패치(340 self-update)로 재시작했다.
- **Bench grader 예외 가드**: 잠금 bench.py `envelopes()`/`_smooth`가 "object too deep"로 죽어 Bolt D 44분이 손실됐다. `__main__`의 `run_guarded`가 사례별 예외를 무효 0점 행으로 기록한다. grader 파일은 바꾸지 않았다. V2.1 grader 수정 후보로 기록한다.

**실패·주의:**
- 342(Bolt 74B 조건 D 재실행, 00:03 시작)의 PC llama-server 로그가 00:29 이후 갱신되지 않는다. 마지막 줄은 prompt processing 0.99다.
  - 01:02 기준 33분째 멈춤이고, 원인은 미확인이다.
  - 실행기 timeout 7200 s가 02:03에 bench 프로세스를 끝낸다. 뒤의 350·351·352는 그 다음 실행된다.

### 11-b. 12-10 아침: 지능 중심 전환과 Rust 시작 (사용자 07:19 지시)
- **FC-02 T1 파이프라인 구현** (1d8880a, genesis/integration-01):
  - `genesis rft-sample`: 잠금 Bench V2와 원리×매체 조합이 겹치지 않는 개발 가족 20개(40 브리프, 4-gram 누출 0)에서 학생이 k개 계획을 만들고, 실행 오라클(`bench.grade`를 개발 사례에 적용)이 채점한다. 성공과 실패를 모두 경험으로 저장한다.
  - `genesis rft-select`: 과제별 최고 검증 표본을 SFT 행으로 만든다.
  - `scripts/pc/qlora_train.py`: assistant 토큰만 손실로 쓴다. 프롬프트는 추론 때와 같은 chat template(enable_thinking=False)으로 만든다.
  - LoRA→GGUF 변환에는 llama.cpp b12977 스크립트(MIT)를 쓴다.
  - 오라클로 쓸 수 있는지는 개발 모델이 손으로 짠 계획 2개(1.0점)로만 확인했다. 이 계획들은 학습 데이터가 아니다.
- **Rust 이관 1단계** (5c9dae7): `rust/renat-core`에 Genesis 정규 JSON(Python 호환), RFC 8785 JCS, sha256_obj, rft-select, 누출 검사와 `renat` CLI를 넣었다.
  - 동등성 시험 통과: RFC 8785 벡터 6/6, 무작위 객체 400개, 실제 경험 해시, rft-select·누출 검사 결과가 Python과 동일.
  - 학습(torch)과 잠금 채점기(Python)는 인터페이스 뒤에 둔다.
- **synth-v4 기각** (4c9ebcf): 자리표시자 `OUT_PORT`도 그대로 복사됐다. 완료한 3과제 모두 실패했고, 2과제는 컨테이너 재시작으로 소실됐다.
- **Bench V2 thinking 4096**: 0.062로, 예산을 늘려도 개선되지 않았다(19/36 절단).
- **차단: PC 실행기 기능 확장(학습 환경·학습 스크립트·rft 명령·작업 중 절전 방지)은 사용자 승인 대기.** 자동 self-update 시도가 안전 검사에서 거부됐고, PC의 runner.ps1은 기존 버전으로 복원했다.

### 11-c. 12-10 오후: 첫 실제 가중치 학습 (FC-02 T1 1회차)
- **결과**: 잠금 Bench V2 D 0.100 → 0.102(CI가 0을 포함해 미입증), 보류 개발 세트 0.133 → 0(악화), 망각 없음. **후보 기각.**
- **인프라는 검증됨**: 6 GB에서 4B QLoRA를 최고 3.9 GB로 안정적으로 돌린다. LoRA→GGUF→llama-server `--lora` 평가 경로도 확인했다.
- **다음**: 절차적 커리큘럼 데이터(T1b), 가족 균형, 보류 세트 확대(사전등록 후).
- 상세: [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t1-2026-12-10/RESULTS.md)

### 11-d. 12-10 저녁
- **T1b**(커리큘럼 400행)는 보류 개발 세트를 3배 끌어올렸다(유효 11 → 31%). 잠금 V2에서는 미입증, 망각은 없다. 상세: [T1b RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t1b-2026-12-10/RESULTS.md)
- **T1c** 진행 중: T1b 어댑터에서 이어서 나머지 400행으로 학습한다(PC 작업 3760–3769, 약 5시간 뒤 평가까지 자동).
- **TC-01 QD 파일럿**: 구조 변이로 원리 조합 다양성이 2배가 됐다. 블라인드 짝비교 페이지를 만들었고(키 sha256 8f964b7f…), 사람 평가는 대기 중이다.
- **Rust 이관 3단계**(계획 게이트) 완료.
- **운영:** 장시간 작업 뒤에는 실행기를 재시작한다(F-020).

### 11-e. 12-11 새벽 (사용자 12-10 23:03 지시 반영)
- **평가 분리:** 유효율과 유효 시 품질을 따로 본다. T1b의 향상은 유효율에서만 나왔다(사용자 가설 확인). [SPLIT-ANALYSIS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t1b-2026-12-10/SPLIT-ANALYSIS.md)
- **T1c:** 잠금 V2 0.191(유효 시 품질 0.76)으로 지금까지 최고지만, 망각 −7.5%p로 **기각**했다. 다음 회차부터 망각 방지를 기본으로 둔다. 망각 탐침 v2(120문항)를 사전등록했다.
- **봉인 승격 평가 P1:** 24사례, 저장소 밖에 보관, 해시만 공개(`evals/sealed/`).
- **T2 (진행 중):** 의도 우선 탐색 120쌍으로 ORPO 학습 중이다. 품질 신호를 직접 학습한다. PC 작업 3783~3800.
- **TC-01:**
  - 법칙 발명 v2(유계 문법 + 4배 장기 안정성): 20~25칸, 새로움 0.9~3.0.
  - **Table V2 엔진으로 렌더 성공 4/4:** LCE 모듈 → Table의 격리 python worker → 네이티브 DSP. 중복 엔진은 없다.
  - v1 발명 대부분이 장기적으로 불안정했다는 정정을 기록했다.
- **T3 준비:** 법칙 발명 능력의 내재화. 학습 874행, 미지 조합 평가 목표 439개, `law-eval`. 기반 모델 기준선 측정을 대기열에 넣었다.
- **Rust:** 4단계(법칙 시뮬레이터, 64배 빠름).
- **운영:** F-020이 작업 10여 개 뒤에도 발생했다. 대기열 중간에 self_update를 넣어 예방한다.

### 11-f. 12-11 아침
- **T2 기각:** 15 step 동안 선호 로그 오즈 차이가 0 근처에서 움직이지 않았다(방법 수준의 무효과).
  - 유효 시 속성: 보류 개발 +0.16, 잠금 V2 D −0.15. 두 구간 모두 0을 포함한다.
  - 보류 개발 유효율 −5.6%p, 망각 탐침 82.5%.
  - [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t2-2026-12-11/RESULTS.md)
- **다음 학습 T1e = 자기증류 리플레이**(망각 억제 먼저). 기반 모델의 자기 답 160행을 섞고, 탐침과의 분리는 테스트로 고정했다. 사전등록은 `research/genesis/fc/t1e-replay-2026-12-11/`.
  - PC 대기: `jobs-pending/` 3801~3813. 리플레이 생성(37966)이 끝나면 `scripts/mix_rows.py`로 `var/pc/t1e/t1e-train.jsonl`을 만든 뒤 `jobs/`로 옮긴다.
- **T3 검증기 수정:** check_grammar가 임의 JSON에서 예외를 낼 수 있었다(law-eval 중단 위험). 이제 모든 입력에서 예외 없이 판정한다.
  - Rust `renat law-check`와 1,606건 퍼징 패리티를 맞췄다.
  - 기준선 측정 전에 PC에 반영했다.
- **F-022:** T2 B 평가 중 llama-server가 생성 도중 멈췄다. 실행기에 `ABORT` 파일을 추가해 현재 작업과 서버를 끌 수 있게 했다. 학습 시간 상한은 8시간이다.

### 11-g. 12-11 오전
- **TC-01 라이브러리 학습:** 검증된 발명에서 생성 규칙을 추출한다. [README](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/tc/library-learning-2026-12-11/README.md)
  - 오라클을 통과한 법칙에서 반복 구조를 뽑아 새 원시 요소로 쓰면, 처음 보는 seed에서 발명 탐색의 이륙(12칸 도달)이 빨라졌다.
  - 이륙까지 중앙값 8,300 → 4,600회, 20개 중 16개에서 빨랐다. p = 0.0076.
  - 무작위 매크로 대조군은 효과가 없었다. 이득은 매크로 구조가 아니라 추출한 지식에서 온다.
  - 범위가 아니라 속도의 개선이다. 기존 생성기도 15,000회 안에 거의 모두 이륙했다.
  - 첫 5,000회 실험의 사전등록 재현 기준은 **실패**했고 그대로 기록했다. 이 실패는 위의 속도 차이가 예산 5,000 근처에서 잘린 결과로 설명된다.
  - **계층 추출:** 알려진 패턴을 원자로 바꾼 뒤 다시 추출하면 상위 규칙이 나온다. 이 상위 규칙이 발명을 더 빠르게 했다(5,800 → 3,400, p = 0.021). 추출이 누적된다는 첫 증거다. 단순 재추출은 포화했고, 이 결과도 기록했다.
- **T3 기준선:** 기반 모델은 유계 문법 적합 0/60(파싱은 100%)이다. T3 학습은 T1e 뒤에 대기 중이다.
- **망각 탐침 v1과 v2의 불일치:**
  - v2 기준: 기반 95.0, T1b 92.5, T1c 92.5, T2 91.7.
  - v1 기준: T1c의 망각은 −7.5%p로 나왔지만 v2에서는 기준 안이다.
  - T1c 판정은 소급해서 바꾸지 않고, 약한 신호로 기록했다.
- **T1e 학습 중:** step 51/70, 약 13:00 종료 예상. 평가 연쇄와 T3 연쇄가 자동으로 이어진다.
- **F-023 (12:17):** T1e 학습이 step 61/70에서 실행기와 함께 사라졌다. Claude 데스크톱 앱 재시작과 같은 시각이다.
  - 대응: 학습기에 체크포인트와 자동 재개를 추가했다. 재개 결과는 CPU 시험에서 비트 단위로 같다.
  - T1e를 12:52에 처음부터 다시 시작했다. 약 18:20 종료 예상.
- **TC 직접 비교:** 기존 생성기 대 2단계 라이브러리(L0+L1), 같은 seed 500–519. 이륙까지 중앙값 7,700 → 3,800회, p = 0.0022.
- **법칙 시뮬레이터:** 지속 Rust 프로세스로 바꿔 평가가 2.9배 빨라졌다. 탐색 결과는 같다.
- **T1e 결과 (18:30):** 망각은 막았다(탐침 v1 100%, v2 95.8%, 기반 92.5/95.0). 잠금 V2 D는 0.105로 사전등록 기준(T1b 0.109 초과)에 미달했다 → "리플레이가 학습을 상쇄"로 판정했다.
  - 보류 개발 세트와 B 조건의 유효 시 품질은 지금까지 중 가장 좋다(참고). [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t1e-replay-2026-12-11/RESULTS.md)
  - 잡음 크기를 재기 위해 잠금 D를 3회씩 더 측정하도록 대기열에 넣었다(3850–3862).
- **T3 학습 중:** 18:31 시작, 약 21:30 종료 예상. 이어서 law-eval과 망각 탐침을 잰다.

### 11-h. 12-11 저녁 (사용자 19:42 지시: D-DIRECTION-2026-12-11b)
- **Table 공통 계약 정렬:** Table `claude/v2-p0-03` 6c4d670에서 `tools/lce_conformance.py`와 새 `tools/test_messages.py`가 바뀌었다. RENAT AI 사본과 `UPSTREAM.json`을 다시 고정했고, 34개 파일 해시가 모두 같다. AGENT_API.md는 이 브랜치에만 있다(main에는 아직 없다).
- **실제 작품 1:** 발명 법칙 3개를 연쇄로 이은 60초 시청각 작품이다. Table 엔진과 에이전트 API만으로 만들고 다듬었다.
  - 사용한 API: render, sensitivity, lane, loudness, export.wav, proposals(격리 적합성 검사 2/2 통과).
  - 잡음 대조 작품과 기계 지표를 비교했고, 블라인드 청취 페이지를 만들었다(키 봉인).
  - `research/genesis/tc/artwork-2026-12-11/`
- **T3 평가 체계:**
  - `invent.diagnose`(오라클 단계별 판정)와 `scripts/t3_score.py`로 지표를 분리했다: 문법, 오라클 단계, 조종성, 품질, 목표 범주 일치·거리, 장기 안정, 내장·학습 법칙 대비 새로움, 학습 법칙 복제 여부.
  - 비교군: 문법 제약 디코딩(GBNF)을 건 기반 모델(대기열 3861b), 그리고 최선-K 탐색(같은 60 목표).
  - 탐색 기준선의 오라클 통과율: K=1에서 3.3%, K=10에서 38%(라이브러리 사용 시 58%), K=100에서 100%.
- **어댑터 분리와 요청별 라우팅:** 서버 하나에 T1c와 T3 어댑터를 올리고, 요청마다 배율을 정한다(`genesis --lora`). 사전등록했고 PC 3870–3879 대기 중이다.
- **TC 라이브러리 검증:**
  - 기능 중복 0쌍.
  - 틈새 편향 없음: 희소화 풍부도 중앙값 78 대 55.5.
  - 고차 연산자(반-단일화)로 문법을 확장한 실험은 **효과 없음**이었다. 닫힌 문법 안의 조합은 함수 공간을 넓히지 않는다.
  - L2 포화 실험이 진행 중이다.
  - 다음: 의미가 새로운 연산 계열을 경험으로 선택하고, 상태 구조를 확장한다.
- **운영:** 라이브러리 생성기의 약 9%가 T3 문법 깊이를 넘는 것을 발견했다. 깊이 제한을 선택 사항으로 추가했고, 기존 실험의 재현성은 유지했다.
- **12-11 밤 결과 요약:**
  - **T3:** 사전등록 기준 충족. 처음 보는 행동 조합에서 오라클 통과 13%(기반 0%), 통과한 법칙의 품질은 모든 탐색 기준선보다 높다. [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t3-law-2026-12-11/RESULTS.md)
  - **라우팅:** 경로별 결과가 단독 서버와 완전히 같다. 어댑터를 합치면 간섭이 크다. [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/routing-2026-12-11/RESULTS.md)
  - **잠금 V2 반복 측정:** greedy라 회차 사이 변동이 거의 없다. 판정력은 사례 수에서 나오므로, 같은 모델 반복은 중단하고 사례를 늘린다.
  - **의미가 새로운 연산(frac·sign):** 표현 공간을 실제로 넓힌다(칸 25.5 → 33). 닫힌 문법 안의 고차 연산자는 효과가 없었다.
  - **진행 중 (PC 3882–3885):** T3와 문법 제약 기반 모델의 제안 각 400개, 그리고 문법 제약 기반 law-eval(GBNF 수정 후 재실행). 다음은 `scripts/t3_seeded_search.py`로 씨앗 탐색 비교다(사전등록 완료).

### 11-i. 12-11 밤 (사용자 22:25: 실행 경험 기반 지능 발전, main 894f760)
- **구현:**
  - `genesis/repair.py`: 환경에서 시험한 수정. 후보 60개 × 최대 3단계 중 엄격히 나아진 검증 단계만 남긴다.
  - `scripts/traj_build.py`: T3 자기 제안 400개에서 에피소드를 만들어 Experience 레지스트리에 기록하고, 토큰을 맞춘 S1/S2/S3 세트를 만든다.
  - 학습기 다중 턴 손실 마스킹.
  - `law-eval --repair N`: 첫 시도와 수정 후를 분리해 보고한다.
- **비교 대기열 (PC 3910–3946):** 기반+하네스, T3+하네스, 그리고 S1/S2/S3 학습(T3에서 이어서) 각 약 2.6시간 + 평가. [사전등록](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/traj-2026-12-11/PREREGISTRATION.md)
- **그 앞 (3890–3902):** 문법 v3(frac·sign) 기준선 측정과 T3v3 학습.
  - v3 기반 모델은 문법 적합 0/60이다.
- **씨앗 탐색 진행 중:** 제안 400개에서 통과는 T3 41개, 문법 제약 기반 모델 7개였다. 문법 제약 기반 law-eval은 60개 모두 dead였다. T3의 이득은 문법 준수만으로 설명되지 않는다.
- **작품:** 사용자 청취 결과, 확장 문법 작품(C)이 가장 선호됐다. 너무 빠른 법칙은 `speed` 매개변수로 늦췄고, X/Y 청취 비교가 대기 중이다.

### 11-j. 12-12 새벽 (사용자 23:58 외부 흡수 우선, 00:27 초경량화 지시: main abf0f07, Table f38993c)
- **흡수 실측 (재연구 없이 최소 검증):**
  - **Stitch(MIT) 대 자체 L0 추출기:** 사전등록, 20쌍. 이륙 중앙값 3,600 대 5,800으로 Stitch가 더 빠르다(p = 0.001). → **Stitch 채택.**
  - **Hullyeah 마이크로 모델 레시피:** 오라클을 증류한 16-32-16-1 int8 법칙 후보 점수기. 1,248 B, AUC 0.777(float과 int8 동일), 27 µs. 정확한 오라클은 그대로 판정한다. 벽시계 비교가 진행 중이다(`micro-eval.json`).
  - **타입 제약 배선(PLDI 2025):** 조건 T, PC 3903–3907.
- **표현 경량화 (Sculta, Beyond Plain MCP, HDSL 흡수):**
  - `genesis/compact.py`(CPS): 한 줄 DSL, 포트 타입으로 해석하는 의미 참조, GBNF.
  - plan_v2로 손실 없이 낮춘다(800/800). 출력 토큰은 1.77배 적다.
  - 잠금 V2 조건 C를 PC 39045/39065에 넣었다. [사전등록](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/cps-2026-12-12/PREREGISTRATION.md)
- **관측 경량화 (Sculta delta observe, Cochlea digest 흡수):**
  - `genesis/table_digest.py`, Table 변경 없음.
  - 실제 41노드 작품에서 45,699 → 902 토큰, 편집 delta 35 토큰.
  - 편집 16개로 F 대 G를 비교한다(Table이 판정). PC 39125/39126에 넣었다. [README](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/observe-2026-12-12/README.md)
- **Table main:** p0-03이 병합됐다(4cf55f6). LCE-01 계약 파일은 6c4d670과 같으므로 재고정이 필요 없다.
- **승인 필요 (미요청):** llama-quantize/imatrix 작업 유형(양자화 파레토), 프런티어 비교(유료·외부 전송).
- **12-12 03:00 결과:**
  - **T3v3:** 사전등록 기준 충족. 통과 0.60(기반·v2 어댑터 0), 망각 −0.8%p, 통과 법칙의 34/36이 frac·sign을 쓴다. 약점은 목표 범주 일치 0.35다. [RESULTS](https://github.com/ronarkim-max/RENAT-AI/blob/genesis/integration-01/research/genesis/fc/t3v3-2026-12-11/RESULTS.md)
  - **타입 배선 T:**
    - 기반: 유효 5 → 13/36(p = 0.008), 기준 충족.
    - T1c: 9 → 14.
    - T2(선언 순서)는 기각. 다음은 Tc(순환 선택만 제거)다.
  - **CPS:** C와 C2 모두 0/36으로 기각. 4B 모델은 학습하지 않은 표기를 쓰지 못한다. 같은 데이터를 CPS로 학습하는 T1b-CPS를 등록했다(PC 3960–).
  - **관측 digest G:** 12/16 대 F 16/16, 토큰 −80%. 기각. 원인은 타입 누락(문자열로 쓴 수) 3건이다. G2(타입 표기)를 등록했다.
  - **엔진:** 마이크로 점수기 채택(이륙 −24%). law-sim 다리 v2로 같은 탐색이 1.9배 빨라졌고 결과는 비트 단위로 같다.
  - **PC 대기열 순서:** harness-t3 → T3v3 하네스와 제안 400개 → 기반 G2/Tc → T1c C2/Tc → 궤적 S1–S3(약 8시간) → T1b-CPS.
- **운영 발견 (12-12 03:40):**
  - runner는 한 번의 목록 순회(pass)를 시작할 때 작업 파일 목록을 스냅숏한다. 순회 중에 넣은 작업은 다음 순회나 self-update 재시작 뒤에야 실행된다.
  - 그래서 중간에 넣은 기반 창(39185–391891)은 궤적 S1 학습 뒤 3921 self-update 다음으로 밀렸다. 작업 이름의 정렬 순서와는 관계없다.
  - 급한 작업은 self-update 직전에 넣는다.
- **T3v3 후속:**
  - 자기 제안 거절 샘플링은 기각했다(T=0.8에서 정확 일치 1/400).
  - 하네스 수정으로 회복한 것은 0건이다.
  - 학습량 가설로 T3v3b(+800행)를 PC 3970–3976에 등록했다.
- **12-12 07:00:**
  - **채택:**
    - v3 시스템 통합(SYS-V3): 이륙 1,400 → 400, 최소 구성은 Stitch + 씨앗이다. `genesis law-invent`로 한 번에 호출한다.
    - G2 digest: 16/16, 토큰 −79%.
    - T3v3 씨앗 탐색.
  - **기각:**
    - Tc: 효과 없음. 순환은 노드 구성의 문제다. 타입 하네스의 실제 프롬프트 비용이 5배임을 확인했다.
    - C2(T1c): 0/36.
    - 궤적 S1: 첫 시도 8 → 0, 반복 SFT로 인한 모드 붕괴.
  - **대기:**
    - Tl(2단계 문맥 축소).
    - 배선 편집 F 대 G3.
    - S2·S3, T1b-CPS, T3v3b.
- **12-12 11:40 (사용자 10:08: 승인 대기 전부 승인):**
  - **양자화 파레토:** runner 허용 목록에 추가했다. 사전등록을 마쳤고, PC 39419-40xx/41xx가 S3 학습 직후에 돈다.
  - **프런티어 비교:** 승인됐지만 API 키가 필요하다. 사용자에게 업체와 키 위치를 물었다. 키는 채팅에 받지 않고 PC 환경 변수로 받는다.
  - **중요 정정 (다양성):**
    - T3(v2)의 통과 8개는 같은 법칙 하나였다. T3v3의 통과 36개는 11개 법칙이다.
    - 궤적 S2의 통과 27/60은 서로 다른 첫 답 4개로 이루어진 모드 붕괴다.
    - law-eval에 `distinct_passing`을 필수 지표로 추가했다.
  - **배선 편집:** G3(연결 id)는 기각했다. 의미 기반 rewire(G4/F4)를 PC 39415–39417에 넣었다.

### 11-k. 12-12 afternoon (user directive 16:07: the core bottleneck is the neural network itself; absorb external weights/data/recipes)
- **Basis:**
  - Locked V2: Opus 5.5 0.639 vs RENAT best 0.271 (frontier-2026-12-12/RESULTS.md).
  - The Codex audit found that 4B self-training stayed near the random-reassignment expectation.
  - A2 C-renat failed to link perception → cause → edit (F-029).
- **Exposure and scoring (checked and preserved):**
  - The 36 locked V2 briefs went to Anthropic twice (EXPOSED.md). No further transfer.
  - The 12-09 vs 12-11 base D difference (0.1335 vs 0.0866) was caused by the server settings changing three cases' outputs. Paired comparisons all use same-day baselines.
  - The audit's corpus vote fix exists only on the audit branch and does not affect these experiments.
- **Plan:** `research/genesis/neural-2026-12-12/PLAN.md`; pre-registration `PREREG-9B.md` (adoption and T3v3b-cancellation rules fixed before measurement).
- **Execution:**
  - Qwen3.5-9B HF (Apache-2.0): shards 1, 2 and 4 match sha256. Shard 3 was a size-correct sha mismatch, renamed `.bad` and re-downloading.
  - Prepared chain 39419-4999..5044: mmproj → F16 → Q8_0 → imatrix → Q4_K_M → speed/ppl → 9B evaluation → same-day 4B base/best evaluation.
  - T3v3b (3970–3976) moved to jobs-held (waiting on the 9B decision).
- **A2 pilot:**
  - All 3 rounds done for A, B, C-renat and C-claude.
  - Blind listening page published (artifact "A2 블라인드 청취"); key sealed in `art-2026-12-12/blind/`. **Waiting for the user's listening results.**
- **New failures:**
  - F-028: the t3v3 LoRA won't load onto our own conversion GGUF, so every quant law-eval failed.
  - F-029: the 4B critic invented a parameter and misread the sensory values.
  - F-030: fetch_finalize couldn't read ExitCode. Patched in the repo copy; the live runner is not updated yet and needs self_update.
- **Next:**
  1. Run the 9B chain and apply the pre-registered verdict.
  2. If 9B is adopted, try perception through the mmproj (vision) path, e.g. spectrogram/frame images of Table renders, alongside sensory understanding.
  3. Distillation from open-weight teachers (not frontier) with diversity conditions.
  4. Retry GPT-6.3 Astra after 12-19 13:00 (nothing locked will be sent; new locked transfers need approval).

### 11-l. Night of 12-12 into 12-13 (user approval 22:32 + intelligence-absorption strategy doc)
- **percept-eval approved:** added to the live and repo runners (local only; the CLI path was removed). It takes effect after the runner restarts at 3971 self-update.
- **F-028 root cause:**
  - b12977 convert_hf_to_gguf fuses attn_qkv+gate and ssm_beta+alpha, but the LoRA converter does not.
  - Fixed with `scripts/lora_fuse_qwen35.py`, a block LoRA that is numerically exact.
  - Live load and quality check: jobs 3980–3987.
- **T3v3b:** keep running (decision). It is already at about half of 100 steps; aborting wastes the time spent, and the T3v3 diversity question is still open. The 9B QLoRA smoke test (3977) follows it.
- **S-CAUSAL (new):**
  - Causal maps from Table-rendered single-edit perturbations for A, C-claude and C-renat (177–179 renders each).
  - The A2 critics' edits barely move the level; only Bin.curve does.
  - Graph vs map conditions separate causal reasoning from missing information.
  - **causal-eval subcommand needs approval.** Jobs are staged in jobs-held/4010–4019.
- **Correction:** the frontier gap is +0.368 [0.165, 0.552], not +0.45. The 9B speed figures were restated with their measurement conditions.
- **Scheduled check:** 05:45 KST for the overnight results.

### 11-m. 12-13 large-scale absorption round (user directive 11:08)
- Survey and selection: `research/genesis/absorb-2026-12-13/SURVEY-AND-SELECTION.md` (about 50 searches/reads; separates permissive and non-commercial rights).
- **Running now (existing approvals):**
  - DIST-T: remaining 9B teacher samples (4061a–c).
  - ENS: law-invention ensemble seeds, T3v3b and 9B proposals (4070–4079), then law-invent in the cloud (PREREG-ENS).
- **Quantization:** our low-bit conversions lose the adapter effect (OFF-equivalent recipe: 0.183 vs OFF 0.60). Adapters are limited to Q8_0 or OFF.
- **Waiting for approval:**
  - Downloads: Bolt E4B + DFlash, Gemma-4-E4B + audio mmproj, Qwen3.5-9B UD-IQ3_XXS.
  - `scripts/pc/adapter_tools.py` pyscript (merge→quantize, TIES/DARE adapter merging).
  - causal-eval.
  - Policy: whether non-commercial perception assets (Music Flamingo, MuQ, SongEval) may be used for research evaluation and teacher roles only.

## 11-n. 12-13 afternoon: leap exploration results (genesis/integration-01)
- **WM-1/1b/1c (world model): adopted** (research/genesis/world-2026-12-13/RESULTS.md).
  - Single-edit map + additive prior + active search with real renders.
  - Beats LLM / single-edit reasoning by 6–68×; beats equal-budget random render search on 9/12 targets.
  - R² 0.87–0.95.
  - Limits: C-renat 1/4; musical quality not judged.
  - Next: connect intent → feature target → planner → Table ops (art-loop fusion).
- **VS-1 rejected** (0.85×, F-031).
- **ENS rejected:** search-only already passes 0.96 of the 60 law targets. Stop law-SFT investment; a harder target set is needed.
- **DIST-T:** selection done (9B+T 51, 4B+T 41 → both trimmed to 41).
  - PC queue: 4090–4093 (training and conversion), then 4100–4129 (locked V2 D/T, same-day T1c, rft-eval, probe2).
- Approvals still pending: HF downloads (Bolt / gemma-4 audio / 9B UD), adapter_tools.py, causal-eval, non-commercial research assets, A2 blind listening.

## 11-o. 12-13 17:24–23:20: aggressive absorption cycle (genesis/integration-01)
- Approvals applied: HF downloads 3 (all received, sha verified), adapter_tools.py, causal-eval (runner md5 9538cdf1). Non-commercial assets: research / evaluation only.
- **Gemma-4-E4B (Apache-2.0) base, untrained:**
  - Locked V2 T 0.471 vs T1c 0.271 (+0.200 [0.082, 0.328], valid 29 vs 14, p = 0.0003); S-CAUSAL graph 0.985; general_v2 0.933.
  - Audio hearing is at chance (0.315). Bolt E4B and 9B IQ3_XXS not adopted.
  - The Gemma HF weights (16 GB) download was **blocked by auto mode → needs user approval.**
- DIST-T: teacher absorption confirmed (S-9T vs S-4T D +0.087); vs T1c not significant.
- S-CAUSAL: 4B graph 0.56 → map 0.83; 9B 0.84; Gemma 0.985.
- render_fast.ts (identical audio, 7.5×), render_batch.ts, render_nodes.ts (every node's output from one render).
- WM-1 replication 9/12 + WM-1c confirmed.
- WM-2 (cross-work GNN, 2,115 works) not confirmed as a leap (brightness 5/8 wins with no map). WM-2b node supervision rejected (2/4).
- WM-3 (internalization) rejected: student 1.7% vs planner 11.1% (F-032 provenance-gate re-run included).
- Next: Gemma base switch (pending approval), WM-3 rationale distillation, a world-model tool layer, cross-work world model with sign/ranking loss and temporal node signals.

## 11-p. 12-14 midday status (12:50 KST)
- **WM-3b** (Act + parsimonious near-ceiling teacher + Gemma-4-E4B QLoRA): PC 4601b is training. It runs about 370 s/step over 40 steps and should finish around 16:30 KST. After that the chain runs automatically: frontier jobs 4601c0–c4 → convert 4602 → server and evaluation on 30 works 4610–4640 → probe2 and locked T 4645–4646 → stop 4649 → frontier on w6005–6009 (4649z*).
  - Deviation from the prereg: `--max-seqs 320` (of 765 rows).
  - Scoring: `PYTHONPATH=. RENAT_TABLE_DIR=/home/claude/table-main python3 scripts/wm3_build.py score var/wm3-test-act "$PWD/var/pc/wm3/gemma-wm3b/w{seed}.json"` (the template must be an absolute path).
  - Comparison baselines: Gemma base with Act 4/180, Qwen base with Act 1/180, planner 20/180, ceiling 82/180.
- **WM-2c** (direction loss): rejected. Only 2 of 4 features improved and absolute R² collapsed.
- **INV-1 blind-listening artifact** published as "INV-1 블라인드 청취". The key is sealed in `research/genesis/inv-2026-12-14/KEY-sealed-open-after-listening.json`.
- PC file transfer: copy files into `results/xfer/` → `device_stage_files` → `/mnt/user-data/uploads/AI-Work/...`.

## 11-q. WM-3b done (12-14 16:25 KST)
- **Partial confirmation.** Student 16/180 (19.5% of the 82 solvable) vs Gemma base Act 4/180, McNemar p = 0.0075. Below the planner's 20/180. Locked T regressed −0.062 (F-035).
- Frontier on the same 60 items (single shot, Act): Opus 3/60, student 5/60, planner 3/60 (no significant difference; transcendence not claimed).
- Student ∪ planner = 31/180 (complementary) → **WM-3c** fusion prereg registered (adopted if ≥ 26/180 and p < 0.05 against the planner). Implementation: proposal candidates are `data/wm3b/*.json` plus the planner's top-1; the selector is a per-work WM-1b map.
- The PC queue is empty; the runner is idle.

## 11-r. Aggressive cycle started (12-14 17:29 approval, Ralph loop)
- **Approvals:** limited local execution of `fusion_train.py` and the 7 candidate GGUFs. runner.ps1 md5 is now cc573de9 (6 URL prefixes + fusion_train.py; backup at `jobs-held/runner.ps1.bak-20261214`).
- **Gemma-4-E4B snapshot pinned:** `D:\renat-models\gemma4-hf\REVISION.json`. Commit 4ecc2ba; sha256 matches the hub LFS for model and tokenizer; config and chat template blob ids match.
- **fusion_train.py audit:**
  - Revision: `--revision` was only recorded, never verified → now enforced against REVISION.json.
  - Data: silent drops → kept/dropped accounting, aborts if more than 2% dropped; run R kept 318/320.
  - Softcap: in eval it was applied twice to model logits (greedy unaffected, still a bug) → fixed. Training applies it once on the head path (correct).
  - Gradient: projector 0.109, LoRA 0.268 (reaches the projector).
  - Memory: eval was computing full-sequence logits → `logits_to_keep=1`.
  - Hidden states: `hidden_states[-1]` is the normalized last state (`tie_last_hidden_states`). With `output_hidden_states` the KV-shared slice optimization is off, which is correct.
- **Table fmath:** V2-IMPL-25 is not on main; it is on `claude/v2-p0-03` (12-14), `codex/pc-lab-1212` and `audit/independent-20261212`. Worktree at `/home/claude/table-p0`.
  - `act_batch.ts` now uses `lowerActReady` (reuse). zita and marimba measured at RMS 0.0196 and 0.0124, versus 0.0 (silence reported as success) on the main-based Table.
- **New independent holdout:** works 8000–8029 → `var/wm3-hold` and `var/wm3-hold-act`, `var/wm-fusion-states-v2.npz`, `var/wm3-hold-ceiling.json` (build script `var/hold-build.sh`). Before syncing to the PC, check DONE in `var/hold-build.log`.
- **PC queue (in order):**
  1. 4720: FUSION-1 R training (running).
  2. 4721–4727: candidate download finalize (sha256).
  3. 4730–4795: MERGE-1 at λ 0.5/0.75.
  4. 4800–4810: FUSION-1 evaluation, then S, N, Z training and evaluation. **The holdout evaluations (`*-hold`) need `var/wm3-hold-act` and `var/wm-fusion-states-v2.npz` synced to the PC first.**
  5. 4900–5151: CAND-1, 7 candidates × (probe2, causal, T, D, WM-3 on 30 works).
- **Preregs:** FUSION-1, MERGE-1, CAND-1, INV-2.
- **INV-2:** QD run in the sandbox (`var/inv2-qd`); the random arm comes next.
- **Blocker:** the tool-equal loop comparison (render → observe → revise, both student and frontier) is not possible because the PC has no Table/Act runtime. The runner has no node/Table job type, and the sandbox cannot reach the PC server. A user decision is needed: approve syncing Table to the PC plus a runner job type, or another route.
- **Absorption notes:**
  - LatentMAS (ICML 2026, KV/latent sharing), StateBridge (training-free hidden-state alignment), Interlat.
  - PriorZero: LLM prior injected at the MCTS root; the world model's planning supervises the LLM in alternation. This is the template for student↔planner co-learning (WM-3d expert iteration).
  - Audit Before You Merge: TA λ=0.5 and TIES d=0.5 keep the base.

## 11-s. Redesign strategy applied (12-14 18:08 user directive; origin/main CREATIVE_INTELLIGENCE_REDESIGN.md)
- Running experiments are kept: FUSION-1 R training on the PC since 19:07, VRAM peak 4.4 GB, about 360 s/step.
- **New results:**
  - **WM-3b holdout generalization:** 11/180 vs base 1/180 (p=0.002); planner 13.
  - **MERGE-1:** λ=0.5 selected (original set 19/180, general_v2 0.933 = base). Confirmation queued as PC 4800a–d: holdout + locked T.
  - **INV-2 rejected:** the full library gave 169 cells, fewer than INV-1's 190, because dynamics got compressed.
  - **DIFF-1:** at the same wall clock, CMA-ES solved 38/100, gradient 14, hybrid 17, random 9, so the gradient path is ineffective. JAX (DawDreamer Faust 2.85 `-lang jax`) matches Table's Faust execution (waveform corr ≈ 1.0).
  - **CAND-1:** all 7 downloads verified (sha256); evaluation queued in PC 4900–5151.
- **REC-1 (priority 1, graph-native recursive micro-policy):**
  - Data `var/rec-data.jsonl` + `rec-data-b.jsonl` (works 9000–9599; hindsight labels for every intent).
  - Model `scripts/rec_model.py`: R recursive 347K params vs F 1.96M; baselines B1 ExtraTrees, B2 prior, B0 random.
  - Primary evaluation: holdout 8000–8029.
- **Assets:** `scripts/diff/faust_jax.py`, `diff1.py` in the isolated venv `/home/claude/venv-diff`; DawDreamer is GPL-3 (local research use only).
- **PC queue:** 4800 R → 4800a–d MERGE-1 confirmation → 4801–4811 FUSION-1 evaluations and the S/N/Z arms → 4900– CAND-1.

## 11-t. 12-15 00:00 KST status
- **Confirmed:**
  - **MERGE-1:** WM-3b LoRA λ=0.5 (`lora-wm3b-l05.gguf`) — holdout 16 vs base 1 (p=0.0001), T 0.435 (−0.036, within allowance). F-035 resolved.
  - **REC-2:** a goal-conditioned graph micro-network G-R (0.44M) scored 44/114 vs the best heuristic 27 (p=0.0095), Gemma 4B 32 (p=0.043), WM-3b student 27 (p=0.006), and Opus on a 63-goal subset 15 vs 23 (p=0.096).
- **Rejected / not confirmed:**
  - REC-1: R 25 ≈ B2 prior 24; the hindsight data itself is the decisive factor.
  - REC-3: closed loop 54 < open top-3 61 (p=0.039).
  - REC-2 scale: 1,308 works gave 41, no gain over 500 works (44).
  - Recursion (shared-weight) effect unconfirmed in every comparison (R vs F).
  - INV-2 and DIFF-1 (gradient) rejected.
- **Running:**
  - PC 4801: FUSION-1 R evaluation; S/N/Z training and evaluation still to come, about 15–20 h.
  - 4802z: the remaining 13 works of the frontier REC-2 run.
  - CAND-1 in 4900–5151.
  - Sandbox: rec-data-c/d (REC-1b scaling, about 700/3000) and rec-seq (REC-4 intermediate states, 600 works).
- **Next:**
  - REC-4 training (`rec_data_seq.py torows` → `rec2.py train`) and loop re-evaluation.
  - Rescore frontier REC-2 on the full set after 4802z.
  - Score FUSION-1.
  - Score CAND-1.

## 11-u. 12-15 02:30 KST
- **REC-2 ablation:** graph contribution 0 (LOCAL 46 ≥ G-R 44 ≥ NE 42). The cause is neural conditional-effect modeling (LOCAL vs ET p=0.019, vs B-dir p=0.002).
- **REC-2 frontier complete:** Opus 28/114 vs G-R 44 (item-level p=0.014), LOCAL 46 (p=0.006). Work-level sign test not significant (p=0.30 / 0.057).
- **Rejected:**
  - HYB-1: network discrete top-24 108 > network+CMA 74 > CMA-all 21; goals biased toward the grid.
  - REC-4: loop 62 < open 69, p=0.065; intermediate data +8, not significant.
- **Running:**
  - REC-5 (voice/port-targeted, topology needed by construction): data `var/rec5-a/b.jsonl` (works 15000–15599), test `var/rec5-test.json` (works 16000–16099). Next: train PORT/NOPORT/LOCAL (`scripts/rec5.py`).
  - PC: runner relaunched at 02:00 (F-039); 4803a/b real-arm evaluation → 4803c S training → …
- **Sensory track (needs approval):**
  - LAION-CLAP larger_clap_music: Apache-2.0, 1.55 GB, commit a0b4534. Pattern to absorb: CTAG (CLAP + evolutionary search for synth programming).
  - EAR_HEAR (Apache-2.0, ICASSP 2026 SongEval).
  - The sandbox has no HF access → PC download + a PC pyscript (allowlist) needed.

## 11-v. 12-15 06:20 KST
- **REC-5b confirmed:** port-typed GNN 107/373 vs LOCAL 88 (p=0.032), vs NOPORT 85 (p=0.014); work-level also significant. A graph without ports is no different from no graph.
- **REC-5c running:** T1/T3/T8/F8 training (`var/rec5c-*`), new test works 16400–16699 (`var/rec5c-test-a/b.json` → merge into `rec5c-test.json`).
- **FUSION-1 interim:** R orig 13 / hold 10. PC 4803c S training (step ~11 at 04:35; recheck the output mtime).
- **Awaiting user approval:** LAION-CLAP download + `clap_embed.py` (request sent 02:30).

## 11-w. 12-15 11:10 KST
- **CLAP approved and done (08:30):** larger_clap_music a0b4534 at `D:\renat-models\clap-music`. sha verified, weights_only → safetensors. `clap_embed.py` is on the allowlist.
- **SENS-1:** CLAP is blind to time structure, space, dynamics and micro-timbre. Only clipping reaches ≥10% of the between-work distance. The explicit 22-dim channels catch 11/13 interventions, so the two are complementary.
- **SENS-2 (prereg + addendum, crops = halves):**
  - Stimuli 1,568 WAV, plus halves (3,136), are on the PC at `renat-ai/var/sens2w`, `sens2h`, list `var/sens2w-list.txt`.
  - CLAP job `6-4806u-clap-sens2` is queued right after the current N training; it will run around 13:00.
  - Explicit features are done: `var/sens2-feats-{train,test}.json`. `scripts/sens2_train.py` is ready to run once the CLAP results arrive.
- **REC-5c:** depth and recursion effects not confirmed (T1 95 / T3 102 / T8 94 / F8 88 / LOCAL 85). Pooled PORT vs LOCAL p=0.003.
- **REC-6 (long modulation paths, 509 goals):** T1 154 / T3 142 / T8 143 / F8 135, so depth does not help. LOCAL eval is running again (laneB).
- **REC-7:** ADAPT / JOINT8 / JOINTLOCAL training done; evals in laneA (`var/rec7-eval/`).
- **HYB-2 prereg:** continuous off-grid 2-parameter goals, plus an adaptive arm (e). Queued in laneB after REC-6 LOCAL.
- **FUSION-1:**
  - S arm evals finished on the PC; scoring of R and S (orig and hold) is running in laneA.
  - N training `6-4806t`: step 7/40, ~340 s per step, done ~13:00. Then N eval → Z.
- **Sandbox restart at ~10:50 killed background jobs.** Restarted with `var/laneA.sh` and `var/laneB.sh` (PYTHONPATH=repo root is required: `genesis` module).

## 11-x. 12-15 12:00 KST — direction change (user 11:18): from single-parameter edits to real composite creative problems; fusion inside the representation
- **Recorded and closed:**
  - REC-6: depth and topology rejected on long paths (LOCAL 153 ≈ T1 154).
  - REC-7 ADAPT: rejected; the gate collapsed to round 0.
  - Side finding: JOINT8 112 > T8 94 (p=0.027).
  - REC-7b (MIX soft gate): evaluating. Note: it always runs 8 rounds, so it saves no compute.
  - HYB-2 (continuous 2-parameter goals): running, 64/130. Low priority; the single-edit line is being wound down.
- **New flagship SYN-1 (`research/genesis/syn-2026-12-15/`):** sound → Faust program.
  - Full-stdlib trees: feedback, physical models, reverbs, time-varying modulation.
  - Pattern absorbed from Synth-JEPA and PEACE (code MIT; **PEACE weights CC BY-NC not used**).
  - Own ~1.4 M joint program–sound model; structural evolution runs inside the learned space without renders, and only the top 8 are rendered.
  - Data: `scripts/syn/gen.py` (DawDreamer, local GPL only), `var/syn/tr1001…1010`, about 2,000 per 12 min.
  - Table equivalence: median MSS 0.53 vs 14.6 between programs.
  - Next: `model.py train var/syn/m1 var/syn/tr10*`, then `search.py` with arms evo8/retr8/lat8/evo64/lat8evo56 and evo512 on a subset.
- **FUSION-1:** S 16/8 vs R 13/10. Within-model latent swap queued (`6-4812-*`). Hypothesis: the sender is the bottleneck — frozen WM-2 states may carry no answer-relevant information.
- **GPU-HOLD:**
  - Runner: while the file exists, no new job starts, the model server is stopped, and VRAM is reported in `results/gpu-hold.json`.
  - `renat-pc\gpu-hold.ps1` acquire/release/status. Acquire waits for the running job and never kills it.
  - Table proposal branch `claude/ai-gpu-hold` (film.ps1 calls acquire/release); it needs a merge decision by the Table side.
  - Effective at the `6-4806v` self-update. Not syntax-checked: pwsh install in the sandbox was blocked. **Check that the runner restarts right after the self-update.**

## 11-y. 12-16 09:50 KST (user 12-16 07:28 directive)
- **PC:**
  - The overnight stop was a Start-menu sleep at 23:20 (event log), not a reboot.
  - On wake, 21 CAND jobs fast-failed with no model server (F-042).
  - The CAND queue (225 jobs) is held in `jobs-held/cand-2026-12-16/`; the 21 invalid runs are kept as `RERUN-*`.
  - Runner now: non-zero exit = `failed`; a cascade guard pauses on `PAUSED-CASCADE` after 3 fast failures. Single runner pid 2836, idle; the GPU is free for Table.
- **FUSION-1 final: rejected.**
  - Holdout R 10, S 8, Z 8, N 7. R with a deranged latent at test 8, with a zeroed latent 6; all n.s.
  - Sender probe: latent ≈ node type, redundant with the text digest. Bottleneck = sender.
  - Replacement direction: TransNAR / LatentMAS pattern with a sender trained for the receiver's question.
- **SYN-1:** render-free search rejected; retr8 (8 renders) beats evo64 (p=0.002); lat8evo56 < evo64 (p=0.0005).
  - SYN-1b in progress: m2 = 25 k random + ~15 k neighbourhood (nb2001–2005; nb2004 truncated to 3,110 rows, see `nb2004.NOTE`); eval on test2 next.
  - Training checkpoints per epoch; float16 arrays (fix for an OOM).
- **INV-3 prereg:** wake–sleep library invention from SYN-1b solutions; evoL64 vs evo64 on test3 (seed 779).
- **EMB-A2 (co-creation A2):** H (learned + rule evidence) 0.978 > R rules 0.932 (p=4e-6) > L 0.518. 2 ms p95. Paraphrases fail for all arms (a language encoder is needed).
  - Event-shape proposal for Table E0/E1 is in `emb-2026-12-16/INPUT-EVENTS-PROPOSAL.md`.
- **CREATE-1:** no listening answers yet (db empty at 08:00).
- **Sandbox:** restarted twice. Background jobs must be resumable (shards, per-epoch checkpoints, search skips finished targets).

## 11-z. 12-16 11:00 KST (strategy overhaul directive, 10:42)
- Absorption map: `research/genesis/absorb-2026-12-16/ABSORPTION-MAP.md` (CTAG, PNP/JTFS, SOAR/CodeIt, TRM, TransNAR/LatentMAS, Audiobox Aesthetics, Korean streaming ASR).
- **Measured 10× lever:** DawDreamer compile-once slider rendering is 12–51× faster per candidate.
  - **SYN-2 pilot:** RC 4.32 < retr8 5.08 < evoT 5.53 (20 targets, 30 s each).
  - Main run (test5, 100 targets, 30 s): `var/syn/syn2-main-*.json`.
- Closed:
  - **SYN-1b:** memory 8/100 exact; retr8 > evo64 (p=1e-4); predictor-only search rejected. Fine-discrimination ρ = 0.46 (predictor), 0.56 (audio encoder).
  - **INV-3:** 12 invented macros; search help rejected (p=0.56); library prior +validity, +novelty, −diversity.
  - **FUSION-1:** nonlinear probe +7 points beyond node type; receiver uses little.
- **Queued (`var/syn/self1.sh`):** SELF-1, the SOAR loop — practice-target RC search with hindsight traces → m3 fine-tune → retr8 on test6, three arms (memory growth vs internalisation).
- **CREATE-2:** 6 pieces plus a second listening page (artifact 713abc0b). Homogenisation fix in piece2 (form fixed per seed). Listening db still empty (both pages).
- Infra:
  - Space caches memory embeddings per model (saves 10 CPU-minutes per process).
  - SYN memory can be overridden (`SYN_MEMORY`).
  - Fine-tune via `SYN_INIT` / `SYN_LR` / `SYN_EPOCHS`.
  - Never edit a running bash script (bash reads it incrementally); restart it instead.
- 12:15 **SYN-2 main confirmed:** RC beats retr8 on 82/82 (p=4e-15) and evoT on 94/100. RCS (random structure moves) rejected. MSS target-spectra cache added.

## 11-za. 12-16 13:02–14:00 KST (approvals 13:02)
- Approvals recorded with version, source, licence and hash in `research/genesis/absorb-2026-12-16/APPROVED-ITEMS.md`.
  - **Kymatio:** PyPI 0.3.0 has no JTFS, so the source install is main `50d7461` (BSD-3).
  - **text_embed.py:** allowlisted on the PC and queued as 7-0002, but not run.
  - **Audiobox:** the existing checkpoint was reused, sha256 `a4931a7a…`.
  - **Zipformer:** waits for Table's sherpa-onnx code to be located.
- **F-043:** the PC runner has been dead since 07:34 for an unknown reason. A foreign llama-server started at 13:09.
  The runner was not restarted, because its startup sweep would kill that server. **User decision needed.**
- **Audiobox observation of CREATE** (`create-2026-12-15/AES-OBSERVATION.md`): revised > naive on CE/CU/PQ in 6/6
  pieces, which reflects the technical cleanup only. q13 and q17 score low PQ with high PC.
- **SYN-3 (prereg `syn-2026-12-15/PREREG-SYN3.md`):** the distance takes 93% of search time (62.8 ms vs a 4.6 ms render).
  - Arms: RC, RC32 (exact float32 distance, 2× faster) and RCT (34× cheaper screening tier).
  - Running: pilot on test4 (20 targets), then main on test7 (seed 783, 106 valid targets), via `var/syn/syn3.sh`.
- **JTFS re-scoring of SYN-2:** `var/syn/syn2-jtfs.json`, running, 35 of 100 done at the first check.
- **Before 14:00.** SYN-2 checked against JTFS: the retrieval gain holds (p = 6e-19); refinement over retrieval is not confirmed
  (43 vs 37, p = 0.58).
- **Bug fixed:** `program()` was missing a clamp, so 10 of 100 RC programs did not reproduce. The SYN-2 verdict still
  holds on fresh renders.
- **SYN-3 pilot:** the cheaper distance, at 4.3× the evaluations, gains only about 3% (not significant). The main run on
  test7 is running via `var/syn/syn3.sh` and is resumable; score it with `scripts/syn/score_syn3.py`.
- **Next:** structure-level search (mutation and library at the program level) under a distance that agrees with JTFS;
  CREATE-3 form QD; the LatentMAS probe and text_embed, once the runner is back (F-043).
- Table's sherpa-onnx/SenseVoice code was not found in the PC Table working tree or in the local branches paseo-dev/p0.
- **Time-label correction:** the 12-16 report sent at about 14:00 used guessed clock times (14:25, 15:10, 15:20) that
  were later than the real time. All of that work was done between 13:02 and about 14:00. The labels are corrected in
  the documents.

## 11-zb. 12-16 14:01–14:45 KST (directive at 14:01)
- **PC runner fixed and restored** (`research/genesis/pc-ops/RUNNER-OWNERSHIP-2026-12-16.md`):
  - exact ownership ledger (pid + start time);
  - no name- or path-based killing;
  - single-instance lock (90 s self-update hand-over, tested live);
  - a foreign server on 8080 is refused, never killed;
  - GPU-HOLD and `min_free_vram_mib` hold only GPU jobs.
  - Verified in an isolated test root and live. Table's llama-servers (13:15, 14:06) were untouched, and Table's hold
    from 14:19 to 14:23 was honoured.
- **Gemma embeddings ran** (7-0003, 7-0005). **EMB-G rejected:** testB 0.127 vs 0.122. Mean, EOL and zero-shot
  read-outs map only 35% of Korean sound-editing paraphrases to the right attribute. Few-shot (7-0006) is running.
- **text_embed was missing the offline flags** and contacted the Hub kernels check; fixed. No new kernel was downloaded
  today (the cache dates from 12-10).
- **SELF-1 contamination:** about 30% of hindsight pairs were mislabelled. SELF-1 is now inconclusive; trace10/11 and
  m3 are quarantined (`var/syn/trace1-QUARANTINED.NOTE`).
- **ASR:** Table's stack is the base. The Korean Zipformers are KsponSpeech/AIHub-trained with no stated licence, so
  they are not downloaded; a measurement plan is written.
- **Coordination note to Table:** `emb-2026-12-16/TABLE-COORDINATION.md` asks for the AI-side trace of the 148 s turn.
- **Absorption:** visual-program edit networks (Ganeshan et al.), AutoSynth, learned mutation operators. **SYN-4
  (edit network on the Faust DSL) is the next pre-registration.**
- **SYN-3 main** was restarted after a sandbox restart at about 14:08 (3 targets were done), via `var/syn/syn3b.sh` with nice.

## 11-zc. 12-16 15:41–16:05: whole-portfolio balance (directive 15:41), state per axis
| Axis (CREATIVE_INTELLIGENCE_REDESIGN §4) | State | Next real step |
|---|---|---|
| 1 Recursive graph intelligence / own network | REC-2: G-R 0.44 M beat Gemma 4B and the heuristics (44/114). REC-6/7: depth and topology not useful; the single-edit line is closed | LED-1 is the next own small network (structural decisions from execution observation); if it works, move its encoder to G-R-style law graphs |
| 2 Mixed discrete-continuous inverse design | SYN-2: retrieval robust (JTFS-confirmed); CMA gain is metric-specific; SYN-3 pilot null | SYN-4 (audio, residual edit net; data ep1–3 generating) and **LED-1 (laws of change: visuals, physics, control; running)** |
| 3 Latent fusion | FUSION-1 closed (rejected) | LatentMAS probe must separate same-model state sharing from cross-network information (directive 15:41 §6); not started |
| 4 Sensory / aesthetic | SENS-2 rejected; MSS vs JTFS ρ 0.10; Audiobox observation only | no single-metric optimisation; multi-observation reporting is in place |
| 5 Invention + experience internalisation | INV-3 library prior rejected as a search gain; SELF-1 inconclusive (contaminated data, quarantined); traj S1/S2 mode collapse | rebuild SELF on clean traces; LED-1 tests a non-LLM policy learned from synthetic experience |
| 6 Capability preservation / lineage | MERGE-1 done | — |
| Language grounding (EMB) | EMB-G rejected; embedding-variant line closed | grounding through word→transformation data (SocialFX/SAFE/Audealize, licences to check) and behaviour operators across media |
| CREATE | listening databases still empty; CREATE-3 draft (form as a QD behaviour space) | build CREATE-3 pieces |
| Co-creation (Table 0.46 s / 9.8 s) | AI-side trace requested | the deep path's law repair is exactly LED-1's test |
| Voice | Zipformer 174M and Zeroth test downloaded and hash-verified | comparison blocked: runtime/pyarrow install needs approval |
- **Infrastructure:** runner edge cases tested in an isolated root: corrupt ledger kept and replaced, stale (>6 h)
  GPU-HOLD ignored and logged, self-update hand-over, VRAM-unknown → wait. The real runner was self-updated at 15:54.
- **Sandbox restarts** froze the SYN-3 main run. 13 of 65 targets have < 50 renders; an exclusion rule was added
  before scoring. Wall-clock arms in this sandbox are unreliable; prefer render or simulation budgets (as in LED-1 and SYN-4).

## 11-zd. 12-16 16:05–17:07 KST
- **SYN-3 stopped early** (56 valid targets): RC32 < RC (p = 0.009), so `fastmss.mss_exact` is the default distance.
  Tiered screening is rejected.
- **SYN-4 stage A not met:** ED +9.0 points over shuffled (threshold 10). The residual carries the edit *kind*
  (0.80 vs 0.45), not the position. Stage B is not run.
- **LED-1 (laws) rejected:** learned slot choice gives 14.7% vs 12.6% (n.s.), and it hurts at tries = 60.
- **LED-2 rejected on primary:** 16.1% vs 15.5%.
  - It learned cause → operator mappings by itself: not_steerable → insert u, dead → scale / output from a state,
    passthrough → couple.
  - Acceptance and category match went up (match +0.043, p = 0.0025).
  - The gap is now hitting the target behaviour.
- **LED-3 running** (`var/laws/led3.sh`): a structure → behaviour surrogate for laws, imagining 200 edits and
  simulating 20. Prereg `law-edit-2026-12-16/PREREG-LED3.md`.
- **CREATE-3 pieces r22–r27:** 6 distinct cells. Found a bias toward few sections. 3 of 6 keep technical defects that
  the agent-written `revise()` cannot fix for arbitrary forms, so no listening page yet.
- **External absorption that saved compute:** the causal audits of latent communication (2608.04893): content
  transfers only under information asymmetry. The same-model LatentMAS probe was dropped; this explains FUSION-1.
- **Runner:** offline environment for all children; self-update 16:38; edge-case tests recorded.
- **Voice:** Zipformer 174M chunk-32 and the Zeroth test parquet downloaded and hash-verified. The comparison needs
  approval for the runtime (sherpa-onnx), SenseVoice model files and pyarrow.

## 11-ze. 12-16 17:07–17:40
- **LED-3 rejected:** the symbolic structure → behaviour surrogate predicts acceptance (AUC 0.78), but gain, step and
  drift no better than the majority class. SUR 13.6% vs LED2 16.1%.
  - Static-structure "imagination" has now failed in two domains (SYN-1b audio, LED-3 laws).
  - Next: an execution-aware model (a GNN over the program-and-data graph, after Wyrwiński & Krawiec, or a learned
    short-horizon dynamics model), with simulated steps counted in the budget.
- **CREATE-3 frame v3** (agent fixes): per-section gain after gamma, and a constant-layer reduction.
  - v3c: 3 of 6 pieces clean. The rest are blocked by critique norms: loudness contrast demanded of timbral forms,
    and master-only peak handling.
  - Next: a form-relative critique, then the listening page.

## 11-zf. 12-16 18:25 directive (installs approved; research directions)
- **Eval venv** (isolated, runner job `eval_env`): sherpa-onnx 2.0.4, pyarrow 26.0.1 and dependencies, with
  versions, licences and hashes in `APPROVED-ITEMS.md` §6 and `scripts/pc/requirements-eval.lock.txt`. `train-venv`
  is untouched.
- **SenseVoice:** the identical model Table runs, recovered from Table's pinned v2.0.4 WASM archive.
- **ASR comparison** `scripts/pc/asr_eval.py`, same conditions (VAD 0.35 s, 1 thread, 0.1 s chunks).
  - Smoke test on 5 utterances: SenseVoice CER 0.21 at 509 ms compute per audio second; Zipformer CER 0.16 at 59 ms.
  - Full run on 457 utterances: job 8-0012, started 18:42.
  - Two bugs fixed on the way: the VAD segment must be copied before `pop()`; the Zipformer stream must be reset
    after each endpoint.
- **Table session's law composition brought in** (unchanged, from `claude/table-act-faust-2026-12-12`):
  `genesis/compose.py`, `compose_data.py`, `research/table/compose-2026-12-16`, including the 10,000-row handoff.
  - Their learned composition solves 15/30 unseen behaviours vs 5/30 for mutation at 100 simulations, but loses per
    second.
- **INV-4 running** (`var/inv4/run.sh`, prereg `inv4-2026-12-16/PREREG-INV4.md`): RENAT's own network for
  wish → composition, trained on hindsight-relabelled, replay-audited experience with benchmark, eval and locked
  combinations excluded.

## 11-zg. 12-16 18:40–19:45 KST
- **ASR-1** (`emb-2026-12-16/asr/RESULTS-ASR1.md`): Zeroth test, 457 utterances, 4,287 s, 10 speakers, same pipeline.
  - CER: SenseVoice (Table's identical model) 5.42%, Zipformer 174M 5.53%; per-utterance Wilcoxon p = 0.76.
  - Compute per audio second: 398.6 ms vs 57.5 ms. The cost is Table's 0.6 s whole-utterance re-decode for partials.
  - After-end latency p50/p95: 54/143 ms vs 63/75 ms.
  - Zipformer stays comparison-only (rights). Sent to Table via `TABLE-COORDINATION.md`.
- **INV-4 PASS.** RENAT's own 435 k-parameter network: wish → composition of 1,061 parts.
  - Strict 30: 14 exact vs shuffled 1 (p = 0.0002), mutation-100 5 (p = 0.012). learned_compose gets 16.
  - 0.43 s per wish, 31× less than learned_compose. mutation-4000 gets 19.
  - Data: 119,799 hindsight rows with excluded combinations removed; replay audit 0/1000.
- **INV-5 rejected.** Near-miss refiner: 14 vs 14, shuffled 16.
- **INV-6 PASS.** INV-4 proposes 500, Table's linearisation forward model ranks them.
  - 22/30 exact, 44.6 sims, 1.6 s. vs INV4 8:0 (p = 0.0078); vs learned_compose 16 (7:1); vs mutation-4000 19
    using 50× fewer sims.
- **Critique v2** (`create-2026-12-15/RESULTS-CRITIQUE-V2.md`): relative to the plan.
  - 5 of 6 pieces clean, where v1 would have forced changes on 5.
  - r24 still overloads (peak 0.987).
  - Gap: unplanned loudness variation is not checked; any v3 rule is to be declared before use.
  - No listening page until all six are clean.
- **LAT-1a pre-registered** (`lat-2026-12-16/PREREG-LAT1-DRAFT.md`). PC jobs 8-0015 (latent, 1,260 wishes) and 8-0016
  (structured JSON, 60 test wishes) are queued or running.
- **INV-7 pre-registered and running** (`inv4-2026-12-16/PREREG-INV7.md`, `var/inv4/run7.sh`): expert iteration.
  - Practise on realisable held-out combinations, keep the experience, retrain from scratch.
  - Test on held-out combinations that were never practised. Control: an equal volume of random rows.
- **Next:**
  - Score LAT-1a and INV-7.
  - Distil the forward verifier into RENAT's network.
  - Run a second medium (cross-media).
  - Fix r24's overload.

## 11-zh. 12-16 19:45–21:02 KST
- **INV-7 rejected** (F-044): the practice effect is inside training-seed variance. Retraining r0 on identical data
  gives 5–11 of 40; r1 gives 6 and rand1 7.
  - Rule from now on: at least 3 training seeds for law claims.
  - **INV-6R running** (`var/inv4/inv6r.json`): a seed-ensemble recheck of INV-6 vs INV-4.
- **VIS-INV-1 A PASS** (`research/genesis/vis-2026-12-16`): a second medium (2-D visual fields).
  - On 25 never-seen combinations: 46/47/45 of 50 across 3 training seeds, against random 8, shuffled 2 and seeded
    mutation 23.
  - **B (transfer of the law trunk)** is training: 12 models at 1 k / 4 k rows.
- **LAT-1a** (`lat-2026-12-16/RESULTS-LAT1a.md`):
  - C1 not met (L 8 vs L-deranged 4, p = 0.34).
  - The adapter generalises only within the phrasing family it was fitted on.
  - S-v1 failed for a harness reason (no chat template); S-v2 reached 21/60 and beat L 18:5.
  - **Verdict:** the structured channel stays.
- **CREATE:**
  - r24's overload was caused by RMS staging of a 50 dB-crest click stem. Staging v2 (peak cap) makes T1/T2 clean in
    all six pieces.
  - **Listening page 3** (artifact 6a055db8, `answers3`): v2 chosen 3 times, v1 once, catch pair correct.
  - **Absolute verdict: every piece is poor** (quality 1.6, interest 1.4). The listener named raw basic waveforms
    and no flow within sections.
  - **CREATE-4 pre-registered and running** (`var/create/run4.sh`): processed instrument families, note events,
    automation and risers. The scaffold is agent rules, labelled as such. Listening page 4 follows.
- **PC:** 8-0015, 8-0016 and 8-0017 finished; the runner is idle; Table's GPU-HOLD from 19:56 was released at 20:43.

## 11-zi. 12-16 21:02–22:02 KST
- **INV-6R PASS** on the strict 30: 59:9, p = 4e-10, ahead in every seed. No effect on unseen-8 (14:18).
- **VIS-INV-1 B rejected:** law-trunk initialisation is no better than scratch. What transfers is the method, not the
  knowledge.
- **LAT-1a C2:** S-v2 21/60 vs L 8, so the structured channel stays.
  - LAT-1b pre-registered: sender paraphrases. PC job 8-0018 has been running since 21:54; a second latent job
    follows.
- **CREATE-4 built** (`var/create/c4`). Listening page 4: artifact 1c1e4c7f, `answers4`. No answers yet.
- **INV-8 running:** an own forward model (`var/inv4/inv8.json`).
- **Asked the user:** ACE-Step 1.5 download approval (`absorb-2026-12-16/ABSORPTION-MAP.md`).
- **Interim report** sent at 22:02.

## 11-zj. 12-16 22:02–23:57 KST (directive 22:02: ACE-Step approved for local evaluation; aggressive absorption)
- **ACE-Step 1.5 2B turbo:**
  - Downloaded (pinned revision and commit, all LFS sha256 matched, 6.33 GB).
  - `tools\ace-venv` built (6.3 GB, 69 packages with hashes); train-venv and eval-venv untouched.
  - Code reviewed (`emb-2026-12-16/ace/REVIEW.md`); downloaders disabled.
  - **Runs offline:** 66 s per 60 s piece, VRAM 4.8 GB, fp16, DiT-only. 4 of 6 prompts done; a5/a6 ran out of memory
    and are queued again as 8-0042.
  - Records: `APPROVED-ITEMS.md` §7.
- **Runner:** allowlist (exact revisions), `env: "ace"` venv, `ace_eval.py` only in it. Backup
  `runner.ps1.bak-20261216f`; parse check 0 errors.
- **INV-8 not met:** own forward model is +26% over INV4 on the strict set but below Table's verifier (12:30), and
  gives no gain on unseen combinations. INV-9 (test-time learning) is running.
- **VIS-INV-2 not met:** shared tokens give real 59 vs shuffled 48 vs vis-only 47.
- **VIS-INV-3 not met:** relational expert reranking gives real 75, shuffled 66, none 47, vis-only 16; real vs
  shuffled 14:5, p = 0.064.
- **LAT-1b not met:** L-b 9, structured 21.
- **CREATE:** listening page 4 has no answers yet. Post-hoc observation: ACE has sparse spectra and large dynamics,
  where CREATE fills the band.
- **Absorption map:** extended with music internals, cross-media relational work, C2C/LCF/vec2vec, program
  synthesis, world models and visual encoders.

## 11-zk. 12-17 00:00–01:55 KST
- **Law axis:** every new design failed to reach unseen combinations.
  - INV-9 (test-time learning) hurt: 18 vs 32.
  - INV-10 (zero-shot library) hurt: 24/18 vs 32.
  - INV-11 (sleep retrain over 1,960 parts) gave 25 vs 32.
  - The reachability diagnostic (`scripts/laws/reach.py`, `var/inv4/reach.json`) is running.
- **Cross-media axis:**
  - VIS-INV-3b replication failed: the relational gains are within-medium.
  - **VIS-INV-4: operator knowledge transfers for the real shared relation (REG +0.16 vs vis-only) and harms for the
    nominal one (RATE −0.38).**
  - VIS-INV-5: the seen-operator gate failed.
  - **VIS-INV-6: the zero-shot agreement gate gets the transfer sign right 6/6** (ρ 0.49, so not met overall).
  - **VIS-INV-7: self-discovery ranks the real pair 1st of 72**; primary met narrowly (+0.063). Pass-through
    operators transfer; combining operators do not.
- **CREATE:** listening pages 4 (1c1e4c7f) and 5 (a6984172; ACE reference vs CREATE-4) have no answers yet.
- **ACE:** 6/6 reference pieces generated (a5/a6 in job 8-0042).
- **Pending approval request:** Demucs and Basic Pitch (reverse design).

## 11-zl. 12-17 01:55–03:08 KST
- **Cross-media:**
  - VIS-INV-8 rejected: a third medium does not license transfer, because correspondences are pairwise.
  - VIS-INV-9 met 10/12, but the rule "pass-through operators transfer, combining operators do not" gets 12/12.
  - **The robust finding:** pass-through knowledge transfers across media; combination rules transfer only for
    genuinely shared relations (gate per media edge).
- **New third medium:** `scripts/aud/amed.py` (1-D textures, same grammar).
- **Law:**
  - Reachability: the grown library is 1.5–1.9× more reachable; the learner is the limit.
  - INV-12 rejected. INV-8's strict-set gain replicates (154 vs 122).
  - **Law line paused** with the open problem stated (`RESULTS-INV12.md`).
- **LAT:** pooled read-outs do not help; a trainable sender side is needed (parked; needs a PC GPU block).
- **CREATE-5 built** (`var/create/c5`, band allocation, drums, drop-outs). Its proxies show no improvement.
  - Page 6 waits for answers to pages 4 and 5; none yet as of 03:08.
- **Pending:** Demucs and Basic Pitch approval.

## 11-zm. 12-17 03:08–04:50 KST
- **AUD-INV-1 PASS at ceiling:** 80/80 in each of 3 seeds. The method is now shown in 3 media.
- **Structure vs rendering:**
  - ACE cover of CREATE-5 failed in fp16 on Turing (NaN). It ran on the CPU in fp32 at 204–266 s per piece; all 6
    done (`var/create/acecov`).
  - **Pages 6** (C5 vs C4) **and 7** (C5 vs ACE cover) are built in `var/create/listen6`/`listen7` and **held** until
    pages 4/5 are answered (none as of 04:50).
- **INV-13 (categorical behaviour planning) rejected,** worse on unseen (13 vs 32). The law line stays paused; the
  next design must plan in a continuous descriptor space.

## 11-zn. 12-17 07:16–07:42 KST
- **User 07:16:** approved downloading the official Demucs and Basic Pitch code and weights, isolated envs and local
  offline evaluation. The rights to code, weights, training data and outputs are recorded separately; product
  integration and distillation remain separate decisions. Directives: reverse design and absorption across all media,
  cross-media fusion, fundamental quality.
- **Running pipeline:**
  - rev-venv: demucs 4.1.0 and basic-pitch 0.4.0 (ONNX).
  - Demucs HF weights load via a custom sidecar loader. Hashes are in APPROVED-ITEMS §8 addendum.
  - resampy needs a pkg_resources shim.
- **REV-1 A** (calibration on bit-identical regenerated CREATE-5 truth):
  - note F1 is 0.144 (0.173 with a +30 ms shift);
  - only bass→ground is reliable.
- **REV-1 B:** ACE reconstruction identification was 2/6, so it is **NOT MET** (F-045). The random-instrument
  control got 3/6.
- **Listening:** pages 4 and 5 are still unanswered at 07:35; pages 6 and 7 are held.
- **Next:**
  - timbre inversion: search RENAT synth params per stem in the learned space;
  - a structure-only identification test (chroma/onset);
  - item-by-item approval requests for the next external assets (see REVERSE-DESIGN-MAP).
- 07:45–07:55: **REV-2** preregistered and run.
  - **2a** (structure channel only) identified 3/6: NOT MET (F-046).
  - **2b** (timbre inversion) improved every stem fit but identified 1/6: NOT MET (F-047).
  - Conclusion: piece identity lives in arrangement, mix and performance texture. The next own-network direction is
    a learned texture and arrangement model.

## 11-zo. 12-17 08:12–08:50 KST
- **User 08:12** approved downloading the allin1 official code and weights, isolated envs and local offline
  evaluation; directives on external creative-intelligence absorption, error separation and other media.
- **allin1 absorbed** (§9): pinned commit and revision, 8 weights sha-verified, RENAT's own NATTEN shim, sandbox
  venv-a1.
  - **REV-3 part 3 MET:** BPM 6/6 on C5 and 6/6 on ACE; beat F ≥ 0.8 on 4/6.
- **REV-3:**
  - Loader correct on substance; the remix criterion was formally not met because of silent stems (prereg defect,
    F-048).
  - resampy is never called.
  - The loss decomposition shows that one channel alone never breaks identity. Compounding does: REV-1 on C5 is 3/6,
    and REV-1 plus the true global channels is 6/6. **The locus is the production layer.**
  - Oracle-separation transcription F1 is 0.24: pads fail on onsets and bells on pitch.
- **REV-4** (drums, brightness, allin1 grid recovered from audio): C5 4/6 and ACE 2/6, NOT MET (F-049). Drums are
  recoverable, brightness is not. RENAT's renderer is now the binding limit.
- **ABSORPTION-MAP-2** written:
  - arrangement and texture generative models;
  - PDMX (CC-0);
  - other media: ASAL, TemplatePrograms, motion vectorisation, library learning;
  - the fusion loop and the three separate tests.
- **Next:** the approval requests in map §E. Listening pages 4 and 5 are still unanswered (checked 07:35); pages 6
  and 7 are held.

## 11-zp. 12-17 08:45–10:20 KST
- **User 08:45:** approved the Anticipatory Music Transformer (apache-2.0) and PDMX. Directive: overwhelm the
  frontier, extreme absorption, ultra-light and fast, all arts.
- **Fetched and verified** (§10):
  - AMT weights: pinned revision, sha256 match.
  - AMT code: pinned zip.
  - PDMX csv, mid and subsets: Zenodo MD5 match.
  - amt-venv built.
- **AMT** works after the eager-attention fix (F-050); NLL 0.35–1.55 nats/token. Generation runs at 0.3–18×
  real time on the 1660 (no KV cache).
- **CREATE-6:**
  - AMT accompaniment over RENAT melody+bass rendered for s41–s46; page 8 is HELD with pages 6 and 7.
  - In 4 of 6 pieces AMT only continued the control instruments.
- **ARR-1, RENAT's own arrangement GRU** (0.48 M params, PDMX 8,138 songs):
  - unseen songs 3.67 bits vs Markov 4.40 (−16.7%);
  - unseen genre folk −18.8%;
  - no copying.
  - Repetition structure is still about 4× below real.
- **ARR-2** (pointer/copy at lags 1, 2, 4, 8, 16) is running. Validation was 3.08 bits at epoch 5 (ARR-1 3.48). The
  first run crashed in sampling (fixed) and is being re-run for test/OOD/T3.

## 11-zq. 12-17 10:13–10:55 KST
- **User 10:13:** implement and run E1 exactly as in PREREG-E1.md (branch research/e1-prereg-2026-12-17). The doc is
  copied verbatim to genesis/integration-01 at research/genesis/e1-2026-12-17/.
  - Scripts are scripts/laws/e1_{core,probe,data,models,search,run,stats}.py; smoke-tested end to end in /tmp.
  - Implementation choices, recorded:
    - inference uses 1 torch thread (oversubscription measured at 10–30×);
    - B/C draw 300 proposal samples per step (prereg cap ≤ 2000);
    - A's rerank pool is 500, as in INV-6;
    - parameters: A 0.524 M, B 0.326 M, C 0.384 M (cap 0.7 M); S_B and S_C are identical.
  - Pipeline (sequential, sole CPU job) at var/e1/pipeline1.sh:
    probes → seal → data → audit → F → dev-1 training → dev-1 eval and T1E.
- **User 10:30:** operating reorganisation recorded as decisions.md D-OPS-2026-12-17. Work continues autonomously;
  GitHub is the single source of truth.
- **ARR-2 NOT MET (F-051):** −10.7% bits on unseen songs and −13% on the unseen genre, but sampled return structure
  is unchanged.
- **Approval needed:** none at present.

## 11-zr. 12-17 10:55–15:05 KST: E1 steps 1–6 done, step 7 running
- **Probes:** 600k in 35 min. Sets sealed: dev 105 / final 114 / L-approx 6.
- **Data:** 400k sims, audit 0/1000. F is weak (all-6 exact 0.17).
- **Dev 1–3:**
  - A (grow) is best: dev_new 0.229 vs A0 0.152 (+7.6pp, p = 0.0005).
  - B 0.091 and C 0.074 are below A, and 10× training does not help.
- **Power:** 1.00 at n = 114, so no amendment. FINAL-CONFIG committed (bc4788e).
- **Step 7:** final training (4 arms × seeds 10–12) and final evaluation run in var/e1/pipeline_final.sh: two
  streams, then an uncontended re-timing for the cost rule. Estimated about 7 h.
- **Listening:** pages 4 and 5 still unanswered at 15:05.
- **Approval needed:** none.

## 11-zs. 12-17 15:16–16:50 KST
- **User 15:16 / 16:39:** use up to 2 subagents at once, as much as possible, including for non-GPU work.
- **ARR-3** (subagent, PC GPU, 81 s): bits −5.8% and OOD 2.652, but it overshoots repetition about 1.5×, so NOT MET
  (F-052). Next: ARR-4 calibration.
- **ALIFE-1** (subagent; own numpy Lenia, no downloads):
  - MAP-Elites + learned filter vs random: 5/5 seeds, ratio 1.46, so P1 PASS.
  - L vs ME: FAIL. All of the gain is MAP-Elites; the kNN filter only picks survivors.
  - 22,500 non-music traces were saved for the shared abstraction library.
  - Approval candidate: ASAL code plus a pinned CLIP checkpoint, and a runner allowlist entry.
- **E1:** final training 11/12 at 16:49; evaluation follows.
- **Memory:** one OOM kill (a subagent's smoke run, 5.3 GB). E1 was unaffected. Subagents are now capped at about
  1.5 GB RAM.

## 11-zt. 12-17 16:50–17:45 KST (subagents)
- **ARR-4 MET** (PC, 63 s):
  - BCE removed, plus a single τ = 0.9 fitted on validation;
  - test bits 3.0872, OOD 2.6566;
  - lag-4 gap 0.0023, lag-8 gap 0.0193 (limit 0.0229, marginal); copy rate 0.54%.
  - Single seed, so ARR-4R (3 training × 5 sampling seeds) is running.
- **ALIFE-2 MET:**
  - the IMGEP goal-directed arm with an online ensemble beat MAP-Elites 5/5, ratio 1.21 (143 vs 118 cells);
  - prior ALIFE-1 data hurt (GP 1.15);
  - post-hoc ablation: about 60% of the gain comes from the model;
  - traces v1 (60k rows) stay local and can be regenerated.
- **XMED-1 running:** does the ALIFE-2 search abstraction transfer to law composition? If yes, it becomes the first
  shared-library candidate.
- **E1:** final evaluation running in two streams (1,237 rows at 17:16).

## 11-zu. 12-17 17:20–17:50 KST
- **ARR-4R MET** (subagent): 3 training × 5 sampling seeds; all criteria hold, with 14/15 single runs passing.
  - Sampling SE is about 0.01 per run; ARR-4's lag-8 overshoot was noise.
  - Use ≥ 5 sampling seeds whenever a margin is below 0.02.
- **XMED-1 NOT MET** (F-053).
- **Now running (subagents):** CREATE-7 (ARR-4 plans in the RENAT composer; the listening page is held) and XMED-2
  (shared-operator test across Lenia and laws).
- **Kaggle:** connected by the user (HARDWARE.md 7fc4d80). It is a bonus resource; T4 was unlocked at 17:41.
  - This session cannot reach the WSL CLI. A runner change to bridge it was proposed and **rejected by the user**,
    so it is not applied.
  - Kaggle use needs an explicit path decision from the user.
- **E1:** E1-final evaluation at 3.3k rows (17:48), about 5 h remaining.

### 11-zu addendum, 12-17 18:05 KST: Kaggle in use (user approval 17:50)
- The runner `kaggle` job type is live (self_update 9-0046; backup `runner.ps1.bak-20261217k`). It runs only fixed ops
  through the WSL2 CLI (Kaggle CLI 2.2.5): version, quota, push, status, output, list_mine, dataset create, version
  and status. Pushes are allowed only for private kernels with internet off and an explicit machine_shape. The token
  is never read. Note: the earlier "rejected by user" runner change is superseded by this approval.
- Quota at 18:00: GPU 29.97 h of 30 h, TPU 20 h; refreshes 12-19 09:00 KST.
- Private dataset `ronarkim/renat-pdmx-arr1` (arr1.npz, PDMX CC BY 4.0, no licence-conflict rows).
- ARR-5 (PREREG-ARR5): the PC regression reproduces ARR-4 (3.0872/2.6566).
  - Local smoke OK; exit code 0xC0000409 at Windows teardown after all outputs were written (Windows only, watch it).
  - Kaggle smoke v1 failed with my bug (PC entry point ran first); v2 COMPLETE on T4.
  - Full run `ronarkim/renat-arr5` pushed at 18:03. Retrieve it with an `output` job into results\kaggle\renat-arr5.

### 11-zv, 12-17 21:25 KST: AI focus (D-FOCUS-2026-12-17), Kaggle in full use
- **Directive 20:37:** Table's general development paused; RENAT AI focus; Codex works on core intelligence (decisions.md).
- **Main line, INT-1** (SOAR/CodeIt absorption): an LLM learns RENAT's law-search experience and writes whole laws.
  - Kernel `ronarkim/renat-int1-full`, T4, RUNNING since 21:00.
  - Score with `scripts/laws/int1_score.py`.
  - Next in line: INT-2 (refine operator; switching to Unsloth) and INT-S (3B few-shot vs learned experience; draft).
- **ARR:**
  - ARR-5 NOT MET (F-054). The ARR deadline/resume check passed after one fix to the RNG state.
  - ARR-6 (more licence-clean data) prereg is final and its options are verified on the PC.
  - ARR-6 extraction waits until E1 finishes (or for user approval of the PC allowlist).
- **ACCEL-1:**
  - Unsloth 2.93×, VRAM 0.63×, compile break-even about 2.3k steps.
  - Offline wheels dataset `ronarkim/renat-unsloth-wheels` (user approval 21:10); the internet-off smoke passed.
- **Runner:**
  - `kaggle` ops (incl. read-only model discovery and qwen-lm model_sources) added.
  - Internet is allowed only for renat-accel-smoke.
  - An auto-mode block stopped a subagent from editing the allowlist on its own; allowlist changes go through the user.
- **E1 final:** resumes by skipping finished keys. It only progresses while a session is active (the sandbox background is stopped after a reply). Rows 10,889 at 21:24.
- **Rules:** HARDWARE.md (quota-based T4 budget, at most 3 directions, PC RAM rules, logs of hours/precision/cards).

### 11-zw, 12-18 06:55 KST: Ralph loop active (user 06:40, runs until the user stops it)
- **Results:**
  - INT-1 NOT MET (F-055). L0 0.059 vs bar 0.279 and E1 A 0.229. All hits are new laws; 2 combinations reached that no E1 arm reached.
  - INT-2 NOT MET (F-056). SR 0.080 vs S 0.051 (+2.9 pp < +5 pp; margin-0 p = 0.012, descriptive). 8 new combinations reached.
  - The INT-2 final prereg text was committed after the result; disclosed in RESULTS-INT2.
- **User decisions 06:38:**
  - renat-int1, renat-int2 and renat-pdmx-arr1 are kept. File lists and sha256 reported; no locked material, held items, tokens or personal data.
  - Runner Check-KernelDir stays unchanged.
  - INT-3 may upload INT-1's adapter files only, as private dataset renat-int1-lora0, after the file list and sha256 have been reported and the user confirms.
  - INT-3 results must state how the targets were exposed, and are not a same-condition comparison with E1 A.
- **Running:**
  - INT-S smoke (3B few-shot, renat-ints-smoke) since 06:52. Prereg final at commit f8…, see git log.
  - E1 final resumed 06:38 after the pause; it skips finished keys.
- **Queue:** INT-3 (waiting for the user's upload confirmation) → INT-S full → INT-XL → ARR-6 (after E1; the arr6 upload needs approval).

### 11-zx, 12-18 07:30 KST
- **E1 final:** NO promotion (F-057, RESULTS-E1.md, db8bdd7). The cost harness had a bug (it counted its own Rust child as contention); fixed and rerun uncontended, and disclosed.
- **INT-2** labelled exploratory (user 06:46).
- **Coverage:** E1 A 44, INT-1∪INT-2 39, union 57/105.
- **Novelty analysis:** INT hit laws recombine the training dynamics (f0/f1 come from training in 109 of 111); the novelty is in the readout.
- **Adapter dataset:** renat-int1-lora0 uploaded with user approval; tar sha256 c501652e….
- **Running:**
  - INT-3 full and INT-S full on Kaggle T4, since 07:10.
  - ARR-6S on the PC GPU (job 9-4002), run by a subagent. arr6 was extracted in the sandbox.
- **Stop rule (user 06:46):** stop after 2 consecutive misses. INT-1, INT-2 and E1 are all misses. The user said at 06:48 to push on. No new runs start until the user answers; the runs already in flight finish.

### 11-zy, 12-18 08:20 KST (user 07:38: finish running runs; no new training or costly experiments; cost-free analysis only)
- **ARR-6S MET** (RESULTS-ARR6S.md, 04ad1a3): test 2.862 / OOD 2.444, −7.3% / −8.0% vs ARR-4, 3 of 3 seeds. Same size, 3.9× licence-clean data. ARR-6L waits for approval of the arr6 upload.
- **INT-3 NOT MET** (F-058, 34f06e1): TP − P = +0.2 pp. P/TP 0.35 comes from lookup in a shared test-time pool, which is not a same-condition comparison; the exposure method is stated.
- **INT-S:** full v1 ran out of GPU memory before any FS-k number. v2 (gen_group 1, the pre-specified retry) has been running since 08:05 and needs up to about 11.5 h.
- **Analyses:** research/genesis/analysis-2026-12-18/ANALYSIS-E1-INT.md (ec4caf8, 6ba1962) and EXTERNAL-ALTERNATIVES.md (312064a).
  - The collapse on unseen attribute triples is mostly target rarity.
  - At equal simulation counts, A beats every mix with B/C; B/C help only at equal wall-clock.
  - INT's closed f-vocabulary explains why it does not invent dynamics.
  - Candidate paths P1 (INT as dictionary/prior for A, HySynth/PTB), P2 (near-miss → constant fit → residual-term distillation, UDE/PySR) and P3 (portfolio) all need a new sealed set and design-team review.
- **Codex:** neural-operator README only; causal-transfer has the e1_stats fix and F-surrogate counter-examples (not merged).

### 11-zz, 12-18 08:50 KST: strategy D (main 488e23b)
- **ARR-6C data-effect control:** done (local, approved). Data effect −6.0% / −6.6% (3/3 seeds); recipe effect −1.3% / −1.5% (RESULTS-ARR6C.md).
- **Evaluation restructure** (EVAL-RESTRUCTURE.md, 7be2d69):
  - Every dev_new and final target is reachable in the 600k archive by construction, because seal() picked combos seen at least twice in probe.
  - An archive lookup baseline scores 1.0, and earlier promotion criteria did not include it.
  - Confirmed invention (class 3): 0 cases.
- **P2 brief v2** (4361b1e):
  - Taxonomy (i) new combinations of existing ops / (ii) open gauss and step / (iii) new ops.
  - R-desc kept separate from R-dyn.
  - 6 arms (K, A+K, A(v4), R, Rrand, A+).
  - New sealed sets S_new and S_inv (archive-unreached targets).
  - Design-team decisions are pending.
- **Running:** ARR-6L and INT-S v2 on Kaggle.

### 12-18 11:45 KST
- **ARR-6L MET** (2c16924): 2.900 / 2.478, but worse than ARR-6S. Data effect −6 to −7% at both sizes; the capacity penalty shrinks from 2.5% to 1.3% with 3.9× data. ARR-6S remains the best configuration.
- **P2 stage 1 No-go** (F-059; branch research/p2-stage1-2026-12-18 e37ec5a; integration e0a08e7).
  - R (residual + PySINDy) hit fewer targets than K (25 vs 43 of 48); R vs Rrand p = 0.41.
  - Distilled terms are not sparse, and all R and A(v4) hits are class (i).
  - **Surprise:** K, a constant-only CMA-ES on archive near-misses, hit 43 of 48 targets that E1 and INT all missed. But 76% of K's hits have margin < 0.02, and only 15% hold under perturbation (boundary solutions).
- **Done this session (on research branches, nothing merged):**
  - Rust v5 new ops (plog, pdiv) on research/rust-newops-2026-12-18 615e924.
  - v4 grammar.
  - Sealed sets S_new 18 / S_inv 91 + 68.
  - PySINDy venv.
  - ART-EVAL.md and CODEX-COMPLEMENT.md.
- **Running:** INT-S v2 on Kaggle.

## 12-18 12:50 KST (Ralph 루프)
- KC1 확증(S_new 18×10시드×6팔): **1차 K>A 강건 적중은 확증 안 됨** (+0.072, p=0.063). 원시 적중 K>A는 확증(p=8e-5). 강건 적중/180: A 2, K 15, A+K 14, LK 17, X(scipy TRF) 0, KR 18. 모든 적중은 상수 최적화 또는 조합이고, 발명은 구성상 0. 1.56 CPU-h. F-060. integration bb281e4, 브랜치 research/k-confirm-2026-12-18 d8c6c98. **S_new는 소진.**
- S_ext v1(48개) 봉인 sha a99cd226…. 아직 열지 않음. 분포 독립은 아님(dev_new 영역).
- TRANSFORM-INTERNALIZE.md (0939c6e). PREREG-INVP-DRAFT + I1-DESIGN-DRAFT (52ff771): DRAFT이며 승인 대기. refine_pairs 누출 0 확인(cdf6f57).
- 병합 후보: v5 + export 수정, research/rust-newops-2026-12-18 ef3cbe8. 승인 대기.
- INT-S full v2는 Kaggle에서 RUNNING.
- 사용자 결정 대기: ef3cbe8 병합, INV-P FINAL(S_ext 배정, S_inv 철회, v5 고정 사본), I1 전체판/최소판, ARR-6b.

## 12-18 13:30 KST
- ART-1: S·B 렌더 완료(ba682c5, 40클립). PC 체크포인트 verify 일치. 0음 시행 처리 규칙을 FINAL 전에 정해야 함. 게시 없음.
- ROBUST-OPT-SURVEY (4359ff3): KR의 출력 여백 ≠ 상수 강건성. 후보 R1 KW(2단 강건 CMA, pycma), R2 KDC(Lp-Adaptation, MIT 이식본 clone 필요). 결합 실행 약 1.8 CPU-h(추정).
- **S_ext 1회 개봉을 두 후보가 경합:** INV-P/I1과 R1/R2. 사용자 결정 필요.
- INT-S는 RUNNING.

## 12-18 15:00 KST — 사용자 교정 지시(14:39) 적용
- PORTFOLIO-REVIEW.md: 법칙·상수·강건 계열은 I1을 마지막으로 확장을 중지한다. 우선순위는 음악 폐루프(독자 ARR + 외부 비평/AMT + 청취), 예술 판단 보정, 내재화.
- R12(탐색): KW·KDC가 K보다 낫지만 KR보다 낫지는 않다. 이득은 평균 보고에서 나온다. Lp 이식본은 수치 검증 불합격(F-061·F-062).
- ART-1 페이지(slug 7d196989…): 사용자 청취 대기.
- v5: 호환 검사 통과. Codex 감사 대기(87b5db2).
- 진행 중: I1(서브에이전트), ARR 0음 진단 + AMT 기준(서브에이전트), INT-S(Kaggle).
- 주의: list_repos에서 RENAT-AI가 public으로 표시된다. 사용자 확인이 필요하다.

## 12-18 16:05 KST — 세션 이전용 인계 (사용자 요청)
**중단 시점에 진행 중이던 것.** 이 세션이 끝나면 샌드박스 프로세스는 죽는다.
- **I1** (PREREG-INVP FINAL 9a89747, S_ext 1회 개봉 배정)
  - 진행: 발명 단계 fit이 PL8와 POLY3 seed 1·2까지 진행 중이었다.
  - S_ext는 아직 열지 않았다.
  - 산출물: var/i1 (비커밋), research/genesis/inv-2026-12-18/{power-stepA,ttrain}.json
  - 재개: scripts/laws/i1.py에는 끝난 키를 건너뛰는 로직이 있다. CPU 상한은 10 h다.
- **ARR 빈 반주 진단**
  - 비커밋 스크립트: scripts/arr/arr_empty.py, arr_empty_amt.py
  - 진행: ARR-6S·ARR-4R 표본 추출이 진행 중이었다. PC AMT job 9-4005(amt-arrempty2)를 실행했다.
  - 결과 문서 RESULTS-ARR-EMPTY.md는 아직 없다.
- **INT-S full v2:** 마지막 확인(13:43)에서 Kaggle RUNNING. 끝나면 PREREG-INTS로 채점한다.
- **ART-1 페이지** (slug 7d196989-60de-4159-b167-e7bbee4c750c)
  - 응답 0건이다.
  - 응답이 들어오면 scripts/art1/art1_score.py로 채점하고, key는 var/art1/key.json에 있다.

**이번 세션 결론**
- 법칙·상수·강건 계열은 I1을 끝으로 확장 중지(PORTFOLIO-REVIEW ad19137).
- GPT 독립팀(codex/neural-operator-1217@a9ceb62) 검토와 공동 병목 진단은 a72fa07에 있다. 제안 A–D는 토론용이며 결정되지 않았다.
- v5 병합은 Codex 감사를 기다린다(87b5db2).

**사용자 확인 대기:** RENAT-AI 저장소 public 표시가 의도된 것인지.
