# 발명 법칙을 Renat Table V2 엔진으로 렌더 (2026-12-11 02:00)

**경로 (중복 엔진 없음):**
1. `genesis/lce_export.py`가 발명 법칙을 LCE-01 모듈 디렉터리로 만든다(module.py는 닫힌 문법에서 생성, 매니페스트, 해석기 기준 fixture).
2. Genesis 격리 modhost에서 conformance를 통과한다(3/3 모듈, ramp/sine 사례 6/6).
3. `scripts/table/render_invented.ts`가 Table V2 라이브러리(d38264b)로 **비공개 임시 작품**을 만든다. 구성: 느린 구동 → 발명 법칙(Table의 격리 python worker, linux-ns+ro-root+rlimits) → slew/map_range → to_audio → 밴드 제한 톱니파 2개 → 공명 로우패스 차단주파수 + VCA → 소프트 클립 → audio_out. 이것을 Table 엔진이 배치 렌더한다(48 kHz 스테레오, 12초, 약 0.55초 소요).

**결과:**
- `s1_5_4`, `s1_1_0`: 렌더에 성공했다(mp3). 스펙트로그램에서 발명 법칙의 출력이 필터 배음을 열고 닫는 움직임이 보인다(`s1_5_4-sine-spectrogram.png`).
- `s1_5_5`: Table에서 **발산**(state diverged)해 법칙 노드만 실패했다. 하류는 blocked였고 오류는 명확히 보고됐다. Table의 장애 격리는 정상 동작했다.
  - 원인: 발명 탐색은 6초만 검증했고, 렌더는 12초를 구동했다. **장기 안정성 검사(2배 길이 시뮬레이션)를 발명 기준에 추가해야 한다.**

**아직 하지 않은 것:**
- 사람이 들어 보지 않았다.
- 내장 법칙과의 청각적 비교(같은 음향 체인에 내장 법칙을 LCE 모듈로 넣는 것)를 하지 않았다.
- 음향 체인 자체는 연구자가 고정한 것이다. 법칙만 바뀌므로 비교에는 공정하지만, 작품의 완성도를 대표하지는 않는다.
