# P2 격리 설치 기록 · 2026-12-18 09:03–09:10 KST

사용자 승인 12-18 09:02 (4): PySINDy·PySR은 공식 원문·라이선스·의존성·용량·필요성 확인 후 격리 환경에 필요한 것만. SymTorch 코드는 흡수하지 않음(설치·열람 안 함).

## 1. 환경
- venv: `/home/claude/venvs/p2` (시스템 `python3` 3.13.18, `python -m venv`, 신규 생성. 기존 venv 재사용 없음, 다른 venv·var/e1·Kaggle·PC 무접촉).
- 시스템 전역 설치 없음. 모든 pip는 `nice`로 실행.
- 설치 방식: `pip download --only-binary=:all: pysindy==2.1.0` → 휠 sha256 고정 → `pip install --no-index --require-hashes -r req` (아래 잠금 목록). 소스 빌드 없음.
- **총 크기 `du -sh /home/claude/venvs/p2` = 217 MB** (scipy 93 M, sklearn 38 M, numpy 34 M, pip 13 M, pysindy 1.1 M). 휠 캐시 59 MB는 `/tmp/p2dl/all`(임시, 비커밋).

## 2. PySINDy — 설치함
- 공식 원문: https://github.com/dynamicslab/pysindy , PyPI `pysindy`.
- 휠 METADATA: Name pysindy, Version **2.1.0**, `License: MIT`, `Classifier: License :: OSI Approved :: MIT License`, Requires-Python ≥3.10.
- 휠 안 `pysindy-2.1.0.dist-info/licenses/LICENSE` 직접 확인: MIT, 저작권 Markus Quade(2019, sparsereg 부분), Brian de Silva·Kathleen Champion(2019).
- 필수 의존성(METADATA, extra 제외): scikit-learn (!=1.5.0, !=1.6.0, !=1.7.1, ≥1.1), numpy ≥2.0, derivative ≥0.6.2, scipy, typing_extensions. 선택 extra(miosr=gurobipy, cvxpy, sbr=numpyro/jax, dev, docs)는 **설치 안 함**.
- 해소된 전체 목록·라이선스(각 휠 METADATA 확인)·sha256:

| 패키지 | 버전 | 라이선스 | sha256 (휠) |
|---|---|---|---|
| pysindy | 2.1.0 | MIT | b75c1bc760b728eac52a42ee3e3dd97454175e49df29124740ea7dee43a8be39 |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib … | 824025655df929268bfe6b47ed91a00d14209a6f760847cf150be446829e1ce4 |
| scipy | 1.18.1 | BSD (classifier) | fdaf5ea890a6183d0565f51a61799d67081bd5b1cf03c5f4b3fd3732108625c9 |
| scikit-learn | 1.10.0 | BSD-3-Clause | 5fd305166f8215a7ce8a0e2dd98627098328fcf6aaaeb0f012c999e2dc2f9102 |
| derivative | 0.6.3 | MIT | e121926a21e13a5ab1db07e10e26a5e805494a1255eac032c2fba309547e64c9 |
| joblib | 1.6.0 | BSD-3-Clause | 3dbbf9f6e4b592a2357b854608e980fe6390d131d7a82f011a377ef2ebef7aba |
| threadpoolctl | 3.8.0 | BSD-3-Clause | f1b49c82704d50f13ffae019c727b0fa4f6791a58f48f06a09c45face1be66da |
| narwhals | 2.31.0 | MIT | 0c24d825592f8dee23e9fc869d7a129456481f6e7708def3091d04f68efafde6 |
| cloudpickle | 3.1.3 | BSD-3-Clause | 1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb |
| typing_extensions | 4.16.0 | PSF-2.0 | 481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8 |
| importlib_metadata | 10.2.0 | Apache-2.0 | c7a4bf1c7479601f6b8e437cfc14f4f77028ba62a8f34ae95cd93d9774dfba51 |
| lazy-importer | 0.1.0 | Apache-2.0 | bd93fab7bef18e842eea02b839410954d37889140dc64ca4d9680aec6880c739 |
| zipp | 4.1.2 | MIT | b30cb6cd253122169c47de245ca24a86bac2a5d3802ba15bf7ba6414eb9e144d |

- 모두 허용형(MIT/BSD/Apache/PSF). copyleft 없음. 재현: 위 표를 `name==ver --hash=sha256:…` 줄로 쓰고 `pip install --require-hashes`.
- numpy 2.5.5 / scipy 1.18.1은 Codex 기록(CROSSCHECK.md: Python 3.12, NumPy 2.5.5, SciPy 1.18.1)과 같은 버전이다. 시스템 python3의 numpy는 2.5.3(불변).
- **기존 구현 대비 필요성.** 저장소에는 STLSQ·SINDy 구현이 없다(`grep STLSQ|sindy` 0건; `np.linalg.lstsq`만 `invent.py`·`analysis_e1_int.py`에서 잔차 계산용). P2 1단계 증류는 희소 항 선택 + E-SINDy 배깅 포함 확률(§4 안정성 지표)이 필요하고, PySINDy는 이를 MIT로 제공하며 1.1 MB다. 직접 재구현은 AGENTS의 외부 성과 우선 원칙에 반한다. RENAT 연산(tanh, sin, 곱 등) 사전은 `CustomLibrary`로 넣는다.

### 연기 시험 (smoke) — 통과
- 감쇠 진동자 x' = y, y' = −x − 0.2y, x0=(2,0), t∈[0,20) dt 0.01, solve_ivp rtol/atol 1e-10. PolynomialLibrary(degree 2), STLSQ(threshold 0.05).
- 자율계 복원: `(x)' = 1.000 y`, `(y)' = -1.000 x + -0.200 y`.
- 구동 입력(SINDYc, u = sin 0.7t, 계수 0.5) 복원: `(y)' = -1.000 x + -0.200 y + 0.500 u`, 비영 계수 4개(참값 4개), **최대 계수 오차 1.6e-5**.
- 0.07–0.08 s, OPENBLAS/OMP 1스레드, nice. 스크립트(임시 `/tmp/p2smoke/smoke.py`, sha256 4f32762c…eb536)의 핵심:

```python
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2), optimizer=ps.STLSQ(threshold=0.05))
m.fit(X2, u=np.sin(0.7*t), t=t, feature_names=['x','y','u']); m.print()
```
- 이 시험은 설치 동작 확인일 뿐이다. P2 목표(R-desc: 참값 없는 역설계)에서의 성능 근거가 아니다(P2-REVIEW-BRIEF §3).

## 3. PySR — 설치하지 않음
- 확인한 원문(PyPI 휠, `pip download --no-deps`, 설치 안 함):
  - `pysr-2.7.3` (sha256 f60a0ed64f80ede793aaa76c8d579219000b611538f3e19d945cd57736ea76d4): `License: Apache License`, classifier Apache Software License. 필수: click, **juliacall <0.9.37, ≥0.9.36**, numpy, pandas, scikit-learn, sympy, typing-extensions. 내장 `pysr/juliapkg.json`: Julia `=1.10.0, 1.10.3`, SymbolicRegression `~2.7.2`.
  - `juliacall-0.9.37` (e8413f20…6b1b9) MIT, `juliapkg-0.1.28` (e09640eb…48d8) MIT. 첫 import 시 juliapkg가 Julia 바이너리와 Julia 패키지를 내려받는다.
  - SymbolicRegression.jl Apache-2.0, Julia MIT는 P2-REVIEW-BRIEF v1 조사 값이다. **이번 세션에서 재확인 못 함**(아래 네트워크 차단).
  - Julia 용량: 공식 서버에 접속하지 못해 실측 없음. 통상 Julia 1.10 배포본 압축 수백 MB, 패키지·사전컴파일 depot 포함 수백 MB~1 GB대 (**추정, 미측정**).
- **네트워크 시험 (1회):**
  - `julialang-s3.julialang.org:443` → 프록시 `connect_rejected` HTTP 403 ("this session's network settings don't allow this host").
  - `pkg.julialang.org:443` → 같은 거부.
  - `github.com/JuliaRegistries/General` HEAD → 403 (프록시 거부 목록에는 없음. 원인 미확정. 레지스트리만으로는 Julia 바이너리를 받을 수 없어 추가 시험 안 함).
  - 지시대로 중단. 우회 미시도.
- **결정: 설치 안 함.** 이유:
  1. P2 1단계(승인된 6팔)의 증류기는 PySINDy다. A+K 팔의 상수 최적화는 CMA-ES이며 PySR을 요구하지 않는다(P2-REVIEW-BRIEF §8).
  2. PySR은 (iii) 후보의 **선택적 교차 확인**일 뿐이고, 브리프 §2는 (iii)를 (i)·(ii) 잔차가 측정된 뒤 별도 승인으로 둔다.
  3. Julia 런타임이 sandbox에서 받아지지 않는다. 받으려면 julialang 호스트 허용(사용자/관리자 설정) 또는 사용자 PC 실행이 필요하다. 신규 외부 전송·환경 변경이므로 보고만 한다.
- 재개 조건: (iii) 단계 승인 + Julia 호스트 허용. 그때 `JULIA_DEPOT_PATH=/home/claude/venvs/p2/julia`, `PYTHON_JULIAPKG_PROJECT=/home/claude/venvs/p2/julia/env`로 venv 안에 가둔다. pysr 2.7.3이 juliacall <0.9.37을 요구하므로 0.9.36 고정이 필요하다.

## 4. 하지 않은 것
- SymTorch(`torch-symbolic`): 다운로드·열람·설치 없음(LICENSE 파일 부재, 사용자 지시).
- cvxpy·gurobipy·jax 등 PySINDy 선택 extra 없음.
- 기존 venv(llm, train-cpu), var/e1, Kaggle, PC, research/p2-stage1-2026-12-18 워크트리 무접촉.
