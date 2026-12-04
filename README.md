# RENAT AI

우리 가중치로 동작하는 다매체 창작 지능을 연구한다. 2026-12-04에 첫 자체 학습 가중치 실험(RENAT AI 0.1 후보, Qwen3-0.6B 위 LoRA)과 첫 실제 소리+영상 렌더를 실행했다. 결과와 한계는 [RAI-E001](research/rai-e001-renat-0.1.md)에 있다. 외부 공개는 하지 않았다.

- 방향: [VISION](VISION.md), [ROADMAP](ROADMAP.md), [ARCHITECTURE](ARCHITECTURE.md)
- 연구: [CREATIVITY](CREATIVITY.md), [LEARNING](LEARNING.md), [EVALUATION](EVALUATION.md), [HARDWARE](HARDWARE.md)
- 이어서 하기: [RESEARCH_INDEX](RESEARCH_INDEX.md), [작업 원칙](AGENTS.md)
- 검증: 저장소 루트에서 `node scripts/knowledge-pack.mjs --verify` 또는 `node scripts/knowledge-pack.mjs` (로컬 읽기 및 출력만).

## 코드 (renat/)

| 파일 | 역할 |
| --- | --- |
| `principles.py` | 원리 카드 8개와 시뮬레이터(검증기), 오라클 |
| `bench.py` | Creative Bench v0 생성·분할·감사·채점 |
| `prompt.py` · `model.py` | 프롬프트 계약, 교체 가능한 모델 백엔드(`hf:기반[+어댑터]`, `ollama:이름`) |
| `ucr.py` | **공통 작품 계약 UCR 0.2** = Renat Table V1 composition + RENAT 확장, 검증·리비전·보호 구간·Table 왕복 ([계약](research/contracts/ucr-0.2.md)) |
| `runtime.py` | UCR 참조 실행기(결정적, 프레임 단위 + 물리 부분 단계), 원리·배분·바람/회전체/기어/크랭크·조명 연산 |
| `render.py` | 실행기 신호 → 48kHz 소리 + 30fps 영상 + 가상 조명, 렌더 결과에서 다시 측정 |
| `core.py` | 기억·작품 저장소와 계획/렌더/대화 — 모든 접점이 공유 |
| `server.py` · `ui.html` | HTTP API와 채팅 앱(127.0.0.1:4638) |
| `mcp_server.py` | Renat Table 허브용 MCP(stdio) |
| `__main__.py` | CLI |

```
pip install torch transformers peft numpy        # ffmpeg 필요(렌더)
python -m renat bench-audit                       # 분할 누출 감사, 모델 없음
python -m renat serve --model hf:<Qwen3-0.6B 폴더>+<renat-0.1 어댑터 폴더>
python -m renat plan  --model ... "12초짜리 소리+영상 작품. ..."
python -m renat.mcp_server --model ... --home ~/.renat
python tests/test_core.py && python tests/test_mcp.py && python tests/test_ucr.py   # 모델 없이 접점·기억 복구·계약 시험(Table V1 검증기 포함)
python experiments/eval.py --cond R --adapter <어댑터> --out runs/R.jsonl
```

가중치·어댑터·렌더는 Git에 넣지 않는다(.gitignore). 위치와 해시는 [모델 계보](research/model-lineage.md)에 적는다.

## 로컬 연구 위키

Windows에서 **Open Research Wiki.cmd**를 열면 Markdown과 JSON을 읽는 HTML 위키가 기본 브라우저에서 열립니다. 터미널에서는 `node wiki/server.mjs`로 실행합니다.

## GitHub ↔ Obsidian

기존 Second-Brain 볼트 안의 `AgentOS/Projects/RENAT-AI`가 이 저장소의 Git 작업 사본이다. Obsidian에서 이 폴더의 Markdown을 열면 별도 복제본이 아니라 Git이 보는 바로 그 파일을 편집한다. 다른 기기에서는 같은 비공개 저장소를 원하는 볼트 하위에 클론한다. 새 문서의 내부 연결은 두 환경에서 모두 작동하는 상대 Markdown 링크를 쓴다.

작업 전에 `git status`, 필요할 때 `git pull --ff-only`, 작업 후 차이와 출처를 확인해 커밋·푸시. 충돌이 나면 기존 파일을 덮어쓰지 말고 비교한다. Obsidian 편집만으로 원격이 갱신되지는 않는다. 자동 동기화, 회사 운영·에이전트 조직은 설치하지 않았다. 기존 RI 노트는 원래 위치에 보존한 역사 자료이며, 이후 RENAT AI의 현행 지침은 이 저장소에서 관리한다.

가중치, 원음, 미공개 작품 원본, 대용량 데이터 및 비밀은 커밋하지 않는다.

## 2026-12-04 새 연구 방향
[Creative World Intelligence](research/development-plan/CREATIVE_WORLD_INTELLIGENCE.md)와 [1~7단계 연구개발 계획](research/development-plan/README.md)을 현행 방향으로 참조한다. Table V2의 Universal Creative Environment와 공통 작품·실행·편집 계약을 공유하며 물리/공간/인과 추론, 역설계와 편집 가능한 창작 도구 발명을 강화한다. 기존 연구 및 첫 가중치 검증은 유지한다. Table의 관련 개정은 [PR #3](https://github.com/ronarkim-max/Renat-table-v2/pull/3)에 있으며 아직 미병합이다.
