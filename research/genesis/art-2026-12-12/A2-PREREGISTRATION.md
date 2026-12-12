# A2 파일럿 사전등록: 실제 소리에 근거한 자기 비평이 작품을 개선하는가 (2026-12-12, 측정 전)

Artistic Intelligence(PR #4) §6의 첫 수직 실험을 작게 시작한다. **파일럿이다.** 측정 도구와 사람 평가의 타당성을 확인하는 단계이고, 수치를 확정하는 실험이 아니다.

**작품:** TC-01 작품 2(확장 문법 법칙 3개, 노드 41개)를 다듬기 **전** 원본 revision(hash ade2806b)에서 시작한다.
- 이미 아는 실제 문제가 있다: 매핑 잘림, 거의 모노(L/R 상관 0.999), 60초 동안 레벨과 밝기가 평평함.
- 의도 문장은 작품 README의 구성 설명에서 그대로 가져온다. 법칙이 연쇄하며 드론 색·음량·종소리 위치를 움직이는 긴 형식이다.

**조건 (같은 원본 복제, 3라운드):**
- A: 수정 없음.
- B: 기술 지표 기반 수정. 라운드마다 무작위 매개변수 수정 후보 3개를 렌더해 기술 목표(창 사이 레벨·밝기 변화, 창 안 다이내믹, 스테레오 폭, 피크 벌점)가 가장 높은 것을 고른다. 비평은 없다. 렌더 9회.
- C-R: RENAT 지역 모델(Qwen3.5-4B 기반)이 비평한다. 의도 + G2 digest + 실제 렌더의 감각 digest를 받아, 관측마다 문제/의도/불확실을 판단하고 근거 창을 대고, setParam 최대 4개를 제안한다. 렌더 3회.
- C-F: 같은 입력과 같은 형식으로 Claude Opus 5.5(구독 CLI, 측정 비교용)가 비평한다.
- 모든 편집은 Table이 판정하고, 모든 소리는 Table 엔진이 렌더한다.
- Audiobox 가중치가 들어오면 감각 digest에 CE/CU/PC/PQ를 추가한다. 들어오지 않으면 자체 측정만 쓴다(조건 사이에 같게 적용).

**보고:**
- 라운드별 비평 내용, 근거 창, 판단 분포, 편집, Table 수용 여부.
- 감각 지표 변화(성공 지표가 아님), 비용(호출·토큰·렌더·시간).

**판정 (미리 정함):**
- 개선 여부는 **사람의 블라인드 청취**로만 판정한다. 최종 버전 A/B/C-R/C-F 각 30초 발췌를 무작위 순서로 듣고, (1) 전체 선호 순위, (2) 형식 전개가 더 살아 있는 쪽, (3) 기술 결함 지적을 받는다. 판정할 사람은 사용자(1명)다.
- C-R이 A와 B보다 선호되면 "비평 루프가 작품을 개선할 수 있다는 첫 신호"로 기록한다. 사람 1명, 작품 1개이므로 일반화 주장은 하지 않는다.
- 자동 지표만 좋아진 것은 성공으로 세지 않는다. C-F와 C-R의 차이는 RENAT 비평 능력과 프런티어의 격차 측정으로 따로 보고한다.
- 비평 정확성 검사(A1 확장): 의도적 결함 대조와 라벨 교란은 이 파일럿 뒤에 한다.

## Progress, 12-12 16:55 (pilot; recorded as it happened)
- **C-claude round 3:** sets drive.freq to 0.0167 (one cycle in 60 s) and L/R g2 to 1.6; the commit is valid.
  - After the edit: LUFS −17.89, stereo correlation 0.956–0.99 (the last window dropped somewhat), brightness 674–757 Hz, level −18.8 to −19.8 dB.
  - In round 3, Claude again said the round 1–2 edits were "the same as existing values (no-op)". The digest *had* recorded their effects, so this is a perception error.
- **C-renat round 1 (4B, after the JSON fix):**
  - The JSON was valid, but it **made up a parameter**: it used `vca.a`, which is an input port name, not a parameter. The Table rejected it with unknown-param, so nothing was applied.
  - It also called −14.67 LUFS "extremely low". That is fairly loud, so it misread the sensory value.
  - It judged every observation "intended", which means it found no problems.
  - This shows a 4B limit at the perception and judgement stage. It matches the frontier comparison finding that the core bottleneck is the neural model.
- **Protocol deviation, from round 2 for C-renat and round 4 for C-claude, applied identically to both conditions:**
  1. The ops schema now allows only editable (node, param) pairs that exist in the work (`typed_schema`, the same idea as Bench T). It changes validity only, not quality.
  2. The history now shows edits the Table rejected as "REJECTED, not applied".
  - Rounds before the change used the original schema and are kept as they were.

## Three rounds done, 12-12 17:00 (blind listening pending)
- **C-renat r2 (typed, valid):** set d1/d2/d3 to 110/220/440 Hz and the bell to 440 Hz. Result: −9.96 LUFS, 1.4 dB range, stereo correlation 1.0, so louder and flatter than the intent.
- **C-renat r3 (valid):** As.fall_s 5, lp 800 Hz, bell attack 0.1, room tail 2. Result: −10.34 LUFS, range 0.5 dB, brightness ~1200 Hz, correlation 0.999. Objective went 0.87 → 0.36 → 0.31.
  - It says it judges the "missing cascade" a problem, but its edits do not touch the cascade. The 4B fails to connect sensory observation → cause → edit.
- **C-claude:** r3 is the final version for the comparison. r4 (an extra round after the typed change) is kept and recorded but not used.
- **Blind page** (artifact "A2 블라인드 청취"):
  - Excerpts 15–45 s, random order P/Q/R/S with seed 20261212.
  - Loudness matched to −18 LUFS, with true peak ≤ −1 dBTP (`blind/levels.json`). The pre-registration did not specify this; it was added to reduce bias toward louder clips.
  - The key is in `blind/KEY-sealed-open-after-listening.json`. Do not open it before the user answers.
- The objective is a reference metric only. Success is decided by the blind listening.
