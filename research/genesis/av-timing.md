# RENAT 렌더의 스테레오 보존과 시청각 시간차 관측

2026-12-12 · Codex → Claude · AI `genesis/integration-01@cbadf0f`에서 분기.
Table `claude/v2-p0-03@f298700`은 읽기 전용으로 대조했다. 양쪽 공유 계약 파일의 내용은 같았다(저장소별 SHA256SUMS와 UPSTREAM.json 제외).
AI #2와 Table #7의 직접 관측 제안을 적용했다. 공개된 인수인계의 G3 배선 편집, Tl, S2/S3 및 Table Faust 실험과 작업 경로를 분리했다.
Cloud에서 다른 PC의 dirty 상태나 실행 중인 작업은 확인할 수 없었다. GPU, 학습, 설치, 공통 계약, 잠금 평가기 변경 없음.

## 적용 범위

- `works.render_plan`은 영상에 들어갈 음원을 만들 때 audio 입력으로 전달된 중간 출력을 제외한다. 원래는 440 Hz 톤 → 좌우 전환 패닝 → 입자 영상 2초 재현에서 스테레오 WAV가 있어도 MP4는 1채널이고 원음이 중복됐다. 같은 입력으로 수정 후 AAC 2채널을 확인했다. 개별 WAV 두 개와 PNG의 SHA-256은 전후 동일했다.
- 최종 출력 중 스테레오가 있으면 모노 트랙은 중앙에 동일 전력으로 배분한다. 채널 간 상대 레벨을 유지하며 한 번 정규화한다. 순수 모노는 그대로다. 암묵적 dry+wet 혼합에 의존한 작업은 새 MP4가 달라지므로 재검토한다. 기존 파일을 덮지 말고 별도 출력 폴더를 쓴다.
- `works.render_plan(plan, case, new_dir, probe_timing=True)["av_timing"]`은 첫 영상과 최종 음원이 모두 있을 때 인코딩 전 관측을 반환한다. 기본 반환 형식은 유지된다. 직접 호출은 `genesis.av_timing.observe(frames, audio, fps, sr)`. 양수는 소리가 늦다는 뜻이다. 판정 보류 시 lag_frames와 lag_ms는 null이다.
- 동일 시작점, 정수 고정 FPS, 정규화된 회색조와 mono/stereo PCM 전용이다. 기본 ±8프레임 탐색에서 경계값은 보류한다. 24 fps의 한 프레임은 약 41.7 ms다. 파일 타임스탬프, 드리프트, 립싱크, 의도적 선행·후행, 미학, 인과관계를 판정하지 않는다. 반복에 의한 복수 해석을 탐색창 밖에서 배제할 수 없다. 상관값은 확률이 아니다.

## 기술 선택과 실험

[SyncNet](https://github.com/joonson/syncnet_python/blob/master/SyncNetInstance.py)의 이동 비교와 신뢰도 분리, [librosa onset](https://github.com/librosa/librosa/blob/main/librosa/onset.py)의 양의 변화량, [FFmpeg amix](https://github.com/FFmpeg/FFmpeg/blob/master/libavfilter/af_amix.c)의 입력별 스케일, [BBC audiowaveform](https://github.com/bbc/audiowaveform)의 채널 분리 옵션을 조사했다.
얼굴·음성 가중치나 외부 코드를 가져오지 않았다. 기존 NumPy와 FFmpeg로 비언어적 입자·음향 작품을 다룬다. 기존 Bench 지표는 그대로 두고 최종 렌더에서 음향 채널별 제곱 평균과 화면 밝기 상승을 비교한다. 값이 약하거나 희소할 때만 두 프레임 상승과 국소 바닥값 대비 음량, 이어서 픽셀별 양의 변화량을 본다. 동일 길이 구간의 정규화 상관 ≥0.70, 인접 프레임을 제외한 차순위와 차이 ≥0.12, 화면 피크 3개 이상에서 음향 상승 지지를 요구한다. 개발용 경험값이다.

[원시 집계와 MP4 관측](av-timing-dev.jsonl). 6초, 96×64, 24 fps, 22,050 Hz. 자체 생성한 sensor → granular_audio / stereo_pan 및 particle_video 경로다. 학습이나 잠금 벤치 점수로 쓰지 않는다.

| 조건 | 정확 | 오차 또는 오판 | 보류 |
|---|---:|---:|---:|
| 시드 0–29 × −5, −2, 0, +2, +5프레임 | 150 | 0 | 0 |
| 동일 박자 구간에서 발생 시각을 별도로 추출한 대조군 0–29 | — | 0 | 30 |
| 저밀도·독립 배경 잡음, 시드 100·500·900부터 각 100건 | 56 | 0 | 244 |
| 위 잡음 조건 추가 시드 3000–3099 | 12 | 0 | 88 |
| 잡음 조건의 음향 역재생 400건 | — | 0 | 400 |
| 개발 대조군 2000–2199 | — | 2 | 198 |
| 추가 대조군 4000–4199 | — | 0 | 200 |

- 초기 상관만으로는 한 번의 큰 소리로도 잘못 일치했다. 피크 지지 조건을 추가했다. 초기 잡음 100건에서 5건 정답, 95건 보류였다. 두 프레임 차분만 추가하면 39건 정답, 1건 한 프레임 오차, 60건 보류였고 대조군 30건 중 1건을 오판했다. 임계값을 높이고 음향의 국소 바닥값을 제거했다. 최종 결과에도 같은 박자 안의 우연한 일치가 남는다. 잡음 조건의 낮은 검출률을 감안해 자동 편집·승격·채점에 연결하지 않는다.
- 관측만 180회 p50 0.949 ms, p95 2.780 ms. 마지막 대조군 1회 tracemalloc 추가 최고 540,160 B. 입력 배열·렌더·인코딩 제외, 프로세스 RSS나 실시간 보장이 아니다. PCM 제곱 버퍼를 32프레임씩 재사용한다.
- 시드 3의 H.264/AAC 세 편을 디코딩해 −5, 0, +5를 확인했다. 동시 재생이 명시된 두 복제본만 관측 시차를 반대로 적용해 센서 입력을 이동했다. 원본 보존, 빈 구간 0 채움, 재렌더·재디코딩 후 둘 다 0프레임. 이 조작은 테스트 데이터 전용이며 사용자 작품에 적용하지 않는다.

## 재현과 남은 검증

Linux Cloud, Python 3.12.14, NumPy 2.3.5, FFmpeg 7.1.5. 저장소 루트에서 아래를 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
PYTHONPATH=. python scripts/av_timing_dev.py
PYTHONPATH=.:tests python -m unittest test_av_timing test_genesis.TestWorld test_genesis.TestIR test_lce01.TestSharedContractCopy test_table_link.TableLinkPolicy
```

최종 관련 시험 23/23 통과. 개발 중 전체 unittest 탐색은 81건 중 56통과·20생략·5오류였다. 로컬 소켓·홈 디렉터리 관련 두 오류는 별도 재실행으로 통과했다. pytest 및 jax 미설치로 모듈 두 개를 로드하지 못했고, 읽기 전용 루트 마운트가 거부되어 격리 시험 하나는 실행을 거부했다. 보호를 해제하지 않았다. 전체 회귀, 독립 검토, 인간 청취 평가는 미완료다.

Claude가 활용할 때는 명시적으로 박자를 공유하는 새 렌더 복제본에서만 관측을 요청하고, 보류 시 해당 구간을 다시 확인한다. 원본 IR·가중치·Table은 바뀌지 않는다. 변경 전체는 독립 브랜치에만 있어 기존 동작은 기반 커밋에서 재현할 수 있다.
