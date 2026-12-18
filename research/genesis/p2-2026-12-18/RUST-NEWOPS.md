# RUST-NEWOPS — 실행기 새 연산 (P2 분류 (iii) 후보), 격리 연구 브랜치

- 날짜: 2026-12-18. 브랜치 `research/rust-newops-2026-12-18`. 기준: `genesis/integration-01` @1a3395e.
- 승인 범위: 12-18 09:02 사용자 승인. 격리 브랜치에서 Rust law-sim 수정을 허용한다. 실행 계약, 재현성, 안전성, Table 호환을 보존한다. 정본과 main은 바꾸지 않는다.
- **이 브랜치는 병합하지 않았고, 병합을 요청하지도 않는다.** 학습은 0이다. 비용은 CPU 수 분뿐이다(`nice -n 19`, `cargo -j1`).
- 원자료: `rust-newops-results.json`. 재현 명령: `python3 scripts/laws/rust_newops_check.py --base-bin <기준 커밋 바이너리> --n 500`.
- **이 작업은 "발명"이 아니다.** 사람이 연산 두 개를 넣었을 뿐이다. 이 연산이 쓸모 있는지는 P2 (iii) 사전등록 실험으로만 판정할 수 있다(§8).

## 1. 현재 계약 (기준 커밋 1a3395e)

| 항목 | 내용 |
|---|---|
| 법칙 형식 | `{"n", "f": [expr×n], "out": expr, "scale"}`. 상태 갱신 `s ← s + 0.01·scale·f(s,u)`(명시적 Euler). 출력 `y = out(s,u)`. 초기값 `s_i = 0.1 + 0.01·i` |
| 식 | `["var",k]`, `["u"]`, `["c",x]`, `[op1,e]`, `[op2,e,e]` |
| 실행기 연산 (`invent.rs::parse`) | op1 9개: `sin tanh neg sq abs frac sign gauss step`. op2 5개: `add sub mul max min`. **문법 버전과 무관하게 하나의 표**를 쓴다 |
| 문법 버전 (검사기 `law_task.check_grammar`, `renat law-check`) | v2: op1 `sin tanh neg sq abs`. v3: v2에 `frac sign` 추가. v4(p2 브랜치, Python만): v3에 `gauss step` 추가. 모든 버전에서 op2는 5개다. 그 밖의 조건: `f_i = A·tanh(E) − c·s_i` 유계형, `n∈{2,3}`, `scale∈{1,3,10,30}`, `|c|≤100`, 깊이 ≤8, bool은 숫자가 아님 |
| 수치 정책 | 보호 연산이 없다(`sq`, `mul`은 넘칠 수 있다). NaN 규칙은 numpy와 같다. `sign(NaN)=NaN`, `step(NaN)=0`, `max/min`은 NaN을 전파한다. 한 단계라도 상태가 유한하지 않거나 `|s|>1e6`이면 그 궤적을 버린다(`None`/`null`). 마지막에 `y`가 하나라도 유한하지 않아도 버린다. 유계형의 tanh 때문에 유한한 입력에서는 `|s_i| ≤ A/c`이다 |
| 결정성 | 난수가 없다. 모든 값은 f64 순차 계산이다. bridge v2는 f64를 LE hex로 보낸다(bit-exact). Python numpy 대체 경로와 Rust는 sin/tanh의 마지막 ulp가 다를 수 있다(기존 parity 허용치 1e-6, 1e-12) |
| 프로토콜 (`renat law-sim`, JSONL) | `{"set_u",u}` → `{"ok":true}`. `{"law",u_refs}` → `{"yh":[hex|null..]}`. `{"law",u}` → `{"y":[..]|null}`. **잘못된 입력**: 모르는 연산이면 `renat: unknown op X`, exit 2. 형태가 틀리면(인자 부족, var 범위 밖, JSON 오류) panic(exit 101)이고 프로세스가 끝난다. Python `_rust_proc()`이 다음 호출에서 재시작한다 |
| 호출자 | `genesis/invent.py::_sim_all`이 상주 프로세스 하나를 쓴다. 바이너리가 없으면 numpy `simulate`로 대체한다 |

## 2. 설계: 버전별 연산 표 (기존 경로는 바이트 단위로 그대로)

- **실행기 연산 표 = opset.** `OPSET_LEGACY = 4`는 기존 표 그대로다. 문법 v2/v3/v4는 같은 표를 쓰고 검사기만 다르다. **v4는 실행기 변경이 0이다.** `OPSET_V5 = 5`는 legacy에 `plog`와 `pdiv`를 더한다.
- **Rust.** `renat law-sim`은 기본값이 legacy다. 인자 목록, 코드 경로, 오류 동작(exit 2, panic)이 모두 기존과 같다. `plog`/`pdiv`는 기본값에서 여전히 `unknown op`으로 거부된다. `--opset 5`를 줄 때만 v5 경로가 열린다. 이 경로는 **전역 함수(total)** 다. 잘못된 줄에는 `{"error": ..}` 한 줄로 답하고 계속 동작한다. 형태(arity, var 범위, n, 유한 상수와 scale, 깊이 ≤64)도 검사한다. `--opset`이 4나 5가 아니면 exit 2다.
- `renat law-check --v4`와 `--v5`를 추가했다. 기존 `--v3`와 기본값의 출력은 바이트 단위로 같다(§6).
- `ev`에는 `plog`와 `pdiv` 갈래만 더했다. 기존 연산의 계산식은 그대로다. legacy parse는 새 이름을 만들지 않으므로 기존 법칙의 결과는 비트 단위로 같다.
- **Python 기준 구현.** `invent.OPSET = 4`가 기본값이다. `OPSET ≥ 5`일 때만 `ev`와 `to_py`가 `plog`/`pdiv`를 안다. 그보다 낮으면 기존처럼 `KeyError`다. `_rust_proc()`은 OPSET이 바뀌면 프로세스를 다시 띄운다. legacy argv는 그대로다. `GEN_OPS2`를 추가했다. 기본값은 `OPS2`와 길이·순서가 같아서 기존 난수 흐름이 변하지 않는다.
- `law_task`: `OPS1_V4`/`SYSTEM_V4`는 p2 브랜치와 같은 정의다(병합 시 충돌 없음). `OPS1_V5`, `OPS2_V5`, `SYSTEM_V5`, `ops2_for()`를 추가했다. `check_grammar(law, ops1, ops2=None)`는 기본값이 기존 동작이다.
- 기존 법칙 JSON에는 필드를 추가하지 않았다. 버전은 요청 쪽(`--opset`)이 정한다. 그래서 `check_grammar`의 키 집합 규칙과 해시가 바뀌지 않는다.

## 3. 새 연산과 근거

| 연산 | 정의 | 수치 보호 | 역할 |
|---|---|---|---|
| `plog(x)` | `ln(1+|x|)` (numpy `log1p(abs)`, Rust `abs().ln_1p()`) | 인자가 항상 1 이상이라 정의역 오류가 없다. 유한 입력은 유한 출력을 낸다. ±inf는 +inf, NaN은 NaN(그 뒤 기존 규칙으로 버린다) | 압축 응답(Weber–Fechner), 포화하지 않는 느린 성장. tanh의 지수 포화와 다르다 |
| `pdiv(a,b)` | `a/(1+|b|)` | 분모가 1 이상이라 0으로 나누지 않는다. `|pdiv| ≤ |a|`. NaN은 두 입력이 모두 무한할 때(inf/inf)만 나온다 | 나눗셈 정규화, 포화(Michaelis–Menten, Holling II: `u/(1+|s|)`), 상태에 따라 바뀌는 이득(`u·s/(1+|s|)`) |

**v4로 정확히 표현할 수 없다는 증명(개요).** v4 식 G로 `G(x,y) = x/(1+|y|)`가 열린 집합에서 성립한다고 가정한다. `x=1`로 고정하고 `y`를 구간 I ⊂ (0,∞)에 둔다. 트리를 귀납하면 부분구간 J가 있다. J 위에서는 매끄럽지 않은 노드(`abs, max, min, frac, sign, step`)가 모두 한 갈래에 머문다. 이유는 각 노드의 인자(또는 `max`의 a−b)가 J 위에서 해석적이어서, 상수이거나 영점과 정수 도달점이 이산적이기 때문이다. J 위에서 g는 다항식, `sin`, `tanh`, `exp(−x²)`, `±x`, `x−k`, 상수의 합성이다. 이 합성은 **ℝ 전체에서 실해석적**이다(tanh는 실수 위에 극이 없다). 항등정리에 따라 g = 1/(1+y)가 연결구간 (−1,∞) 전체에서 성립해야 한다. 그런데 g는 y=−1에서 연속이고 1/(1+y)는 발산한다. 모순이다. `plog`도 같다(`ln(1+y) → −∞`). 이 결론은 "정확히"에 대한 것이다. 근사(예: 다항식, tanh 조합)는 v4로도 가능하다. 따라서 **행동 수준에서 v4가 못 하는 일을 한다는 주장은 아직 없다.** 그것이 (iii) 실험이 검증할 대상이다.

**넣지 않은 후보**
- `cexp`(잘린 exp). (1) v5에서 `x ≤ 0`이면 `e^{2x} = pdiv(1+tanh x, tanh x)`가 정확히 성립한다(수치 확인: 최대 오차 1.1e-16). 그래서 절반의 정의역에서 pdiv와 겹친다. (2) 잘린 구간에서는 exp도 실해석 함수라 위의 특이점 논증이 통하지 않는다. v4로 표현할 수 없다는 증명이 없다. (3) `out`은 tanh로 감싸지 않으므로 증폭과 넘침 위험이 커진다. 정당화 기준을 채우지 못해 제외했다.
- **지연/유한 기억 원시연산.** `s(t−τ)`에는 이력 버퍼가 필요하다. 그러면 "f는 (s,u)의 순수 함수"라는 2–3 상태 ODE 계약이 깨진다. 상태 차원은 τ/dt에 따라 바뀌고, JSON 형식과 LCE 모듈 형식도 바뀐다. 결정성은 지킬 수 있지만 계약 변경(새 결합 형식)이라 별도 설계와 승인이 필요하다. 지수형 기억은 이미 세 번째 상태(누설 적분기)로 만들 수 있다. 구현하지 않았다.

## 4. 시험 결과 (버전마다 500개, 고정 시드, 구동 4개, N=600)

**Python–Rust parity** (새 바이너리, v5는 `--opset 5`)

| 집합 | 시드 | 궤적 | 수용/거부 불일치 | 비트 일치 | 최대 \|차\| | \|차\|>1e-9인 궤적 | 도약 연산 없는 법칙의 최대 \|차\| |
|---|---|---|---|---|---|---|---|
| v2 | 20261218 | 2000 | 0 | 903 | 2.8e-14 | 0 | 2.8e-14 |
| v3 | 20261219 | 2000 | 0 | 964 | **0.17** | 8 (모두 frac/sign 포함) | 1.6e-14 |
| v4 | 20261220 | 2000 | 0 | 1023 | 9.9e-4 | 3 (모두 도약 연산) | 1.1e-14 |
| v5 (plog 사용 119, pdiv 사용 258) | 20261221 | 2000 | 0 | 1033 | 3.9e-4 | 1 (도약 연산) | 1.4e-14 |
| v5c = v5에서 frac/sign/step 제외 (분석용, plog 135, pdiv 255) | 20261222 | 2000 | 0 | 823 | 1.1e-14 | 0 | 1.1e-14 |

- 해석: **새 연산은 parity를 떨어뜨리지 않는다**(v5c 1.1e-14). 큰 차이는 모두 도약 연산(frac/sign/step)이 있는 법칙에서 나온다. numpy와 libm의 sin/tanh가 마지막 ulp에서 다르면 갈래가 뒤집히기 때문이다. v3에도 있는 **기존 성질**이다(v3의 Rust 출력은 기준 바이너리와 비트가 같다). 다만 기존 단위시험의 1e-6 허용치는 표본에 따라 통과하는 것일 뿐이다(§7 위험 2).
- **연산 단위(200,008개 값, 극단값 포함):** `pdiv` 세 형태(u/(1+0.7), −1.3/(1+|u|), u/(1+|u|))는 **100% 비트가 일치**한다. `plog`는 190,988/200,008(95.5%)이 비트 일치이고, 최대 차이는 **1 ulp**다(numpy log1p와 glibc log1p의 차이).
- **문법 검사:** 생성 법칙은 모든 버전에서 Python과 Rust가 거부 0으로 일치한다. 변형 800건(arity 오류, bool 상수, var 범위, 표에 없는 `cexp`, scale 오류, |c|>100, 유효한 v5 내부 연산)에서 v2/v3/v4/v5 모두 **오류 문자열이 Python과 같다.**

**기존 동작과의 비트 일치** (기준 커밋 1a3395e로 빌드한 바이너리, sha256 `24dd54d4…`와 비교)

| 대상 | 결과 |
|---|---|
| v2/v3/v4 각 500개, bridge v2 응답(각 19,210,548 B) | 새 바이너리 기본값: **동일**(exit, stdout, stderr). `--opset 5`: stdout **동일** |
| 평문 `{"law","u"}` 경로(각 100 요청) | 기본값, `--opset 5` 모두 **동일** |
| `law-check` 기본/`--v3`, 유효+변형 800건 | **동일** |
| legacy에서 `plog`/`pdiv` 법칙 | 기준과 새 바이너리 모두 exit 2, stderr `renat: unknown op pdiv`/`plog`(**동일**) |

**결정성**: Rust legacy v3, `--opset 5` v4, `--opset 5` v5를 각 200개씩 두 번 실행해 바이트가 같다. Python v5 시뮬레이션을 두 번 실행해 같다. 같은 시드에서 생성기가 같은 법칙을 다시 만든다.

**잘못된 입력 (v5)**: 10종(JSON 오류, n/f 불일치, var 범위 밖, pdiv 인자 1개, plog 인자 0개, 미지 연산, scale 비숫자, u 비숫자, 미등록 u_ref, set_u 형식 오류)이 모두 `{"error"}`로 거부된다. exit 0이고, 그 뒤의 정상 요청도 처리한다. Python에서 `OPSET=4`이면 pdiv에서 `KeyError`가 난다. v4 문법은 v5 법칙을 거부한다.

**기존 시험**: `cargo test --release`(2/2), Python 전체 `pytest tests` **107 passed**(기존 100 + 신규 `tests/test_rust_newops.py` 7).

**LCE 모듈 내보내기**: v5c 법칙 중 새 연산을 쓰는 100개를 `lce_module_source`로 만들어 실행했다. 해석기와의 최대 차이는 1.2e-15다(`math.log1p`, `abs`, `/`만 쓴다).

## 5. 성능 (sims/s; 1 sim = 법칙 1개 × 구동 1개, 프로세스 시작과 JSON 입출력 포함, nice 19, 다른 작업과 동시 실행)

| 구성 | N=600, 2000 sims, best of 7 | N=2400, 2000 sims, 9회 교차 실행 중앙값 |
|---|---|---|
| 기준 바이너리, v3 법칙 | 9,784 | 2,362 |
| 새 바이너리 기본값, v3 | 9,601 | 2,318 (−1.9%) |
| 새 바이너리 `--opset 5`, v3 | 9,463 | 2,308 (−2.3%) |
| 새 바이너리 `--opset 5`, v5 | 9,338 | 2,300 (−2.6%) |

- 기본 경로가 약 2% 느려진다. `ev`의 문자열 `match`에 갈래가 하나씩 늘었기 때문으로 추정한다. 측정 잡음과 비슷한 크기다. 채택한다면 연산을 문자열 대신 enum으로 바꿔 상쇄할 수 있다. 그 경우에도 결과의 비트 일치는 같은 시험으로 다시 확인해야 한다.

## 6. Table 호환

- Table(Renat-table-v2)과 공유하는 계약은 **LCE-01 모듈**(`contracts/lce-01`, Table @4bba523)과 그 실행 경로(modhost)다. `law-sim` JSONL과 연산 이름은 RENAT 내부의 Python↔Rust 프로토콜이다. `contracts/`, Table 문서 링크, `tests/test_table_link.py` 어디에도 이 프로토콜이나 연산 표가 나오지 않는다(grep `Renat-table`, `law-sim`, 연산 이름).
- 발명 법칙은 `invent.lce_module_source()`가 만든 **순수 Python 모듈**로 Table에 들어간다. v5 연산은 `math.log1p`, `abs`, `/`로 생성되므로 Table 런타임에 새 의존성이 필요 없다. 모듈 출력과 해석기의 차이는 1.2e-15다(§4).
- 영향: **기존 Table 동작에는 영향이 없다**(기본 경로가 바이트 단위로 같다). v5 법칙을 Table에서 렌더하려면 Table 쪽 변경은 필요 없다. 다만 채택 전에 Table 렌더 확인(기존 12초 렌더 시험)을 한 번 거치는 것이 계약상 안전하다. Table 저장소는 건드리지 않았다.
- **기존 결함 발견(이번 변경과 무관, 고치지 않음):** `lce_module_source`는 `frac`/`sign`을 `_frac(...)`/`_sign(...)`으로 생성한다. 그런데 모듈 템플릿에 이 함수가 정의되어 있지 않다. 그래서 v3 이상에서 frac/sign을 쓰는 법칙은 LCE 모듈로 내보내면 `NameError: name '_frac' is not defined`가 난다. v3/v4 법칙을 Table로 보낼 계획이 있다면 별도로 고쳐야 한다.

## 7. 위험

1. **발명으로 오해할 위험.** v5는 사람이 고른 연산이다. 이것으로 얻은 성과는 (iii) "연산 공급"의 효과다. 시스템이 법칙을 발명했다는 증거가 아니다. 보고 규칙(P2-REVIEW-BRIEF §2)대로 따로 센다.
2. **Python 대체 경로의 재현성(기존).** 도약 연산이 있으면 numpy 경로와 Rust 경로의 궤적이 크게 갈릴 수 있다(v3에서 0.17). 정본 실행기는 Rust로 정하고, 바이너리가 없을 때의 결과를 Rust 결과와 섞지 않아야 한다. v5 연산 자체는 이 위험을 늘리지 않는다(v5c 1.1e-14). 다만 plog는 numpy와 1 ulp 차이가 있다.
3. **수치.** `plog`는 무계(로그 성장)이고 `pdiv`는 분자의 크기를 넘지 않는다. 유계형 f의 tanh가 상태를 묶으므로 상태의 유계 보장(`|s_i| ≤ A/c`)은 그대로다. `out`에는 이 보장이 없지만 v4보다 나빠지지 않는다(v4에도 `sq`, `mul`이 있다).
4. **표현력 증가 = 탐색 공간 증가.** 같은 예산에서 성공률이 떨어질 수 있다. (iii) 실험은 v4 대비 같은 sim 수로 비교해야 한다.
5. **문법 도구 미반영.** `law_task.gbnf()`는 op2를 5개로 고정하고 있다. v5 제약 디코딩을 하려면 확장해야 한다(학습/INT 경로는 이번 범위 밖이라 그대로 두었다).
6. **성능 −2%.** §5 참고.

## 8. 채택에 필요한 것 (아무것도 병합하지 않았다)

1. **사용자 승인**: 이 브랜치를 정본에 반영할지(`invent.rs`, `lawcheck.rs`, `renat.rs`, `invent.py`, `law_task.py`), 그리고 v5를 새 과제 버전으로 열지.
2. **Table 확인**: v5 법칙 몇 개를 Table V2에서 렌더하는 conformance 1회(Table 코드 변경은 없을 것으로 예상). §6의 `_frac` 결함을 같이 처리할지도 정해야 한다.
3. **P2 (iii) 사전등록**: (i)/(ii)(A+K, A(v4))가 닫지 못한 잔차가 **측정으로 확인된 뒤**에만 진행한다(P2-REVIEW-BRIEF §2). 기준은 다음과 같다. 같은 sim 예산에서 v4 대비 v5의 S_inv 도달 수를 비교한다. 도달한 법칙이 plog/pdiv를 **필수로** 쓰는지 제거 시험(제거하거나 v4 근사로 바꾸면 실패하는지)으로 판정한다. 봉인 세트는 바꾸지 않는다.
4. (선택) `ev` enum화로 −2% 상쇄. 그 뒤 §4 비트 일치 시험을 다시 한다.

## 9. 파일

- Rust: `rust/renat-core/src/invent.rs`(`parse_with`, `law_from_json_with`, `plog`, `pdiv`), `src/lawcheck.rs`(`check_grammar_v4`, `check_grammar_v5`), `src/bin/renat.rs`(`law-sim --opset`, `law-check --v4/--v5`).
- Python: `genesis/invent.py`(`OPSET`, `GEN_OPS2`, v5 표, `to_py`, opset별 프로세스), `genesis/law_task.py`(v4/v5 문법).
- 시험: `tests/test_rust_newops.py`, `scripts/laws/rust_newops_check.py`. 결과: `research/genesis/p2-2026-12-18/rust-newops-results.json`.

## Merge candidate (12-18 12:00 KST, user directive 11:40: submit after regression, compatibility and stability checks)
- **Export fix:** the pre-existing `lce_module_source` NameError for laws using frac/sign is fixed by defining `_frac` and `_sign` with numpy semantics. Regression test: tests/test_lce_export_ext.py (export vs reference ev, max diff < 1e-9).
- **Regression:**
  - pytest: 116 passed, 1 skipped.
  - cargo test --release: OK.
  - Legacy law-sim and law-check output stays byte-identical to the 1a3395e binary (v2/v3/v4 × 500, see above).
- **Compatibility:**
  - v5 is opt-in only (`--opset 5` / `law-check --v5`). The legacy path rejects plog/pdiv exactly as before.
  - The LCE export of v5 laws is pure Python (log1p, abs, /).
  - No Table contract change.
- **Stability:** determinism re-run is identical; malformed input returns `{"error"}` and the process keeps going.
- **Not covered:** a Table-side render of exported v3/v4/v5 laws, which needs a Table run.
- **Provenance:** plog and pdiv are HUMAN-ADDED ops. Any result obtained with them must be reported as using human-added operators, never as AI-invented operators.

## Merge-candidate compatibility checks (12-18 13:50 KST, user directive 13:23 item 3)
Script: `scripts/laws/v5_merge_compat.py`. Results: `v5-merge-compat.json`. Three law sets, 40 laws each, seed 20261218.

| Set | JSON round trip | Python↔Rust max diff | Exporter vs interpreter | LCE conformance (vendored) | LCE conformance (Table checkout f38993c tools) |
|---|---|---|---|---|---|
| v4 legacy (any ops) | 40/40 | 1.8e-15 | 1.8e-15 | 40/40 | 40/40 |
| v5 (contains plog/pdiv) | 40/40 | 2.7e-15 | 1.8e-15 | 40/40 | 40/40 |
| v4 (contains frac/sign) | 40/40 | 5.8e-6 | 5.2e-8 | 39/40 | 39/40 |

- **frac/sign row:** the large differences and the one conformance failure (law 6) come from discontinuity branch flips: 1-ulp differences change the frac/sign branch and the error then grows.
  - The same 40 laws were exported with the **baseline** `origin/genesis/integration-01` code. Law 6 fails there in exactly the same way (final 0.014386 vs 0.014380, atol 1e-6). This is a **pre-existing** fixture-tolerance limitation of discontinuous laws, not a regression from v5 or the export fix. `genesis/lce_export.py` is unchanged on this branch.
- **The fix is confirmed:** on baseline, `invent.lce_module_source` raised NameError on 40/40 frac/sign laws. With the fix, 0/40.
- **Table execution compatibility:** the Table checkout's own `lce_conformance.py` and `modhost.py` (sha f025de64 / abfab78e, identical to the vendored contract tools) pass exactly where the vendored tools pass, with the reference executor and no isolation. **Not yet done:** a run inside the Table application itself, i.e. the 12-second render test.
- **Merge status:** NOT merged. The user's condition (12-18 13:23) is to merge after an **independent Codex audit** plus the checks above. The audit request is in `analysis-2026-12-18/FOR-CODEX-AUDIT.md` §v5.
