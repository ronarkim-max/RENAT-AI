# PC 연구 인수인계 · 2026-12-12

`codex/pc-av-1212`에서 실행. PR #3 `cf445b8`을 보존하고 `genesis/integration-01@1427cad`을 전용 브랜치에 반영했다. 최신 배선·모델 큐·양자화·공통 계약에는 손대지 않았다. CPU 단일 스레드, Windows i5-12400F, Python 3.12, NumPy 2.5.5. 기존 운영 모델과 학습 작업은 분리했다. 아래 전부 생성 시뮬레이션과 개발 비교다. 잠금 평가·주관적 예술성·실작품·일반 지능의 입증이나 승격으로 사용하지 않는다.

## 1. 이전 실험과 기계별 회귀

[기존 관측 재현](av-repro.json). `258fcb5` 대 `cf445b8`의 잡음 정답 144→337 / 1,000, MP4 5→25 / 50, 대조군 오판 3→2 / 3,000이 Cloud와 일치했다. 시차 관측 중앙값은 2.976→3.615ms였다. 스테레오와 재렌더를 포함한 기존 25건 통과. 추가로 전체 기울기 코사인 0.65와 중첩 경로 상관 0.68을 결합한 [탐색 후보](av-pilot.json)는 463건을 맞혔으나 오판이 3건으로 늘었다. 구간별 기울기까지 요구한 [다른 후보](av-fresh.json)는 새 시드에서 387→485건, MP4 21→24건, 대조군 오판은 양쪽 1건이나 기존 정답 60건을 잃었다. 두 후보 모두 보류했다. 이번 브랜치의 기본 수치 관측기는 PR #3 그대로다.

Windows 경로의 역슬래시와 예시 모듈 CRLF 변환으로 봉인 검사가 실패했다. 경로를 POSIX 형식으로 비교하고 두 예시의 체크아웃 바이트를 보존했다. 양 저장소의 해시 고정 34개 파일을 대조했다. 잠금 평가 파일은 변경하지 않는다. 새 복제본에서 `git -c core.autocrlf=input worktree add ...`로 원본 LF를 유지해야 한다. Studio 시험은 실제 사용 중인 기본 모델 포트 대신 자체 시험 서버의 없는 경로를 요청한다. Table은 먼저 UI 번들과 Rust 엔진을 빌드해야 한다. 호스트 시작 실패 시 자식을 정리한다.

- `python -m pytest tests -q --tb=no -p no:cacheprovider` Windows 89통과·4실패·19생략(신경망 시험 4건 포함). 실패는 strong sandbox, POSIX 신뢰 루트 모드 2건, 연구 작업 파일 보호 1건이다. Studio와 Table 연동 5/5 통과.
- WSL2 Linux 파일시스템에서 같은 실패 4건을 포함해 `python3 -B -m unittest test_g1prep.TestSandbox test_g2lowend.TestTrustRoot test_genesis.TestTrainingAndResearch.test_runner_blocks_tampering_and_budget test_lce01 test_synth` 23/23 통과. PYTHONPATH=.:tests. 홈 밖 전용 임시 Python 3.14 가상환경, 기존 NumPy 2.5.3 재사용. 기본 시스템 Python은 NumPy가 없고 홈 아래 실행 파일은 격리 시 가려졌다. 256 MiB에서 기본 OpenBLAS는 메모리 할당 실패, 1스레드는 성공했다. 모듈 호스트 한정으로 반영했고 격리와 한도는 유지했다.
- **조건부 결과** Windows 마운트 아래 경로에서 WSL 시험은 22/23이다. 기존 시험은 /mnt/c 자체의 존재도 실패로 본다. 읽기 전용 모듈 경로가 그 아래인 환경은 이 검사를 통과하지 못했다. Linux 경로에서 통과한 것을 다른 환경의 안전성 증거로 확장하지 않는다. Windows 전체 회귀가 녹색인 것으로 세지 않는다.

## 2. 실제 학습과 공개 연구의 적용

[Cooperative Learning](https://arxiv.org/abs/1807.00230)의 음향·영상 쌍 대조 및 구별하기 어려운 불일치 사례 선택, [Synchformer](https://arxiv.org/abs/2401.16423)의 짧은 구간별 표현, [SparseSync](https://arxiv.org/abs/2210.07055)의 희소한 단서·코덱 지름길 경고, [Look, Listen and Learn](https://arxiv.org/abs/1705.08168)의 대응 학습을 조합했다. 공개 논문의 아이디어만 사용했다. 외부 구현·데이터·가중치는 복사하지 않았다. 텍스트·이벤트 메타데이터·시드·정답은 인코더 입력에 없다. 시각은 평균·공간 표준편차·동작 또는 방향별 차분 에너지, 음향은 ¼프레임 RMS 또는 기본음 대비 배음 에너지다. 특징 추출 방법은 과제별로 고정 지정했으며 자동 분류 능력은 검증하지 않았다.

기존 TinyNet 둘에 5프레임 관측을 각각 입력해 16개 은닉 유닛에서 4차원 잠재열을 얻는다. 정렬 길이를 맞추고 각 잠재열을 중심화·정규화한 후 17개 시차의 내적과 고정 거부 로짓을 비교한다. 양쪽으로 기울기를 전파한다. 신경망 파라미터는 총 728개, float64 원소 5,824바이트다. 저장 파일은 Adam 상태와 메타데이터를 포함해 더 크다. 프레임 특징·정규화·거부 기준은 설계한 부분이다. 일반 추론 모델의 가중치는 변하지 않았다.

새 출력 폴더마다 자체 생성 시뮬레이션을 검증하고 Experience 훈련 목록을 생성했다. 훈련 시드 100000–100511, 초기화 17, 배치 16, Adam 0.003, 500단계. 가중치 해시·학습 데이터 해시·저장 후 다음 한 단계 동일성은 각 run 파일에 있다. 서로 다른 시간의 원본·LF 파일은 코드 해시가 달라질 수 있다. 기존 폴더 덮어쓰기 금지. 현재 체크포인트는 PC 전용 실험 폴더에만 있으며 배포 대상에 포함하지 않았다.

[새 1,000건 및 MP4](neural-fresh.json). 시드 60000의 50개 탐색과 61000부터 400개 보정 후 70000부터 새 사례를 비교했다. 선택 기준은 내적 0.60, 차순위와 간격 0.20, 경계 거부다. 훈련과 시험의 생성기가 완전히 독립적이지 않다.

|방법|잡음 정답 / 1000|대조 오판 / 3000|MP4 정답 / 50|
|---|---:|---:|---:|
|기존 수치 관측|384|1|22|
|미학습|0|0|0|
|불규칙 리듬 훈련|465|3|29|
|규칙적 리듬 훈련|478|4|29|
|규칙적 + 역재생 불일치 사례|536|4|30|

보류를 배제한 강제 선택은 초기 38→학습 996, 단순 선형 상관도 996이다. 한쪽 입력을 제거하면 선택형 판정은 모두 보류했다. 마지막 모델은 기존 정답 85건을 잃고 237건을 새로 맞혔다. 잘못된 양성 시차 판정은 없었지만 대조군 오판이 늘었다. 단순 교체는 기각한다. 관측 시간은 기존 3.829/5.662ms, 학습 3.235/4.591ms(p50/p95)다. 기존을 먼저 불렀으므로 속도 우위를 주장하지 않는다.

## 3. 같은 음량에서 방향과 배음 연결하기

합성 줄무늬 방향을 4개 배음군에 대응시켰다. 기본음·리듬·프레임 RMS가 같은 네 트랙 중 한 개와 시차를 동시에 고른다. [256개 예비 시험](binding.json) 뒤 [새 512개 비교](replay.json)에서 전용·혼합·4대1 교대 학습과 지도 선형회귀가 모두 512/512였다. 기존 밝기 관측기는 모두 quiet, 리듬 전용 모델의 동시 정답은 0건이었다. 4대1 모델의 영상 순서를 섞으면 8/512로 하락했다. 같은 모델을 불규칙 리듬 512건에 적용할 때 선택형 정답은 리듬 전용 312, 배음 전용 0, 균등 교대 193, 4대1 교대 256건이었다. 혼합 학습은 기존 능력의 일부를 잃었다. 이 실험에서 선형 모델을 넘었다는 결론은 불가능하다.

## 재현과 다음 작업

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for recipe in irregular regular hard texture mixed replay; do
  python -m scripts.av_pair_train "outputs/trial-$recipe" --recipe "$recipe"
done
python -m scripts.av_pair_eval outputs/trial-hard --compare outputs/trial-irregular outputs/trial-regular --count 1000 --first 70000 --encoded 50 --threshold .60 --margin .20
python -m scripts.av_binding_eval outputs/trial-hard outputs/trial-texture outputs/trial-mixed outputs/trial-replay --first 82000 --count 512
python -m pytest -q tests/test_av_latent.py
```

다음 독립 검증은 새 초기화 반복, 같은 계산량의 선형·비선형 비교, 분포 이동과 코덱 시험이다. 기본 관측·사용자 작품·잠금 평가·학습 큐에 연결하지 않는다. 연구를 끄려면 명시적 실험 명령을 실행하지 않으면 된다. 실행 환경 수정은 7ce766a와 f84dc68, 시청각 연구는 ed4d55d부터 분리되어 있다.
