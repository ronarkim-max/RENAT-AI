# Genesis 샌드박스: 읽기 전용 최소 루트로 강화 — 2026-12-09

## 발견한 결함 (실측)
같은 적대적 모듈(`tests/adversarial/escape_probe`)을 변경 전 샌드박스(c8a1895/d50f9f2)에서 실행한 결과:
- `read_hidden_paths=1`: AI 생성 모듈이 저장소 전체를 읽을 수 있었다. 숨김 검사(`scripts/lce001_run.py`), 참조 해법, 잠금 평가, trust 템플릿이 모두 보였다.
- `write_system=1`: 컨테이너에서 `/usr`에 쓰기 성공(시험 파일은 삭제함).
- `exec_from_tmp=1`: /tmp 실행 가능.

모듈 세션이 `ro_paths=[REPO, module]`로 실행되고, 샌드박스는 `$HOME`만 가리는 구조였기 때문이다. WSL2에서 그대로 쓰면 `/mnt/c`(Windows 드라이브)도 보였을 것이다. 이전의 "strong" 판정은 이 경로를 검사하지 않았다.

## 조치
- `genesis/sandbox.py`: tmpfs 루트 + chroot로 바꿨다.
  - `/usr /lib* /bin /sbin /etc`와 호출자의 `ro_paths`만 같은 경로에 읽기 전용으로 둔다.
  - 그 외에는 workdir(쓰기 가능), 비공개 `/proc`, `/tmp`(noexec), `/dev` null/zero/urandom만 있다.
  - 환경 변수는 `env -i`로 비운다.
  - 방법은 Table V2 `src/core/python-worker.ts`의 SANDBOX_SH(PC WSL2에서 16/16 차단 보고)와 같다. 공유 런타임이 아니라 같은 방법의 Python 쪽 적용이다.
- 모듈 세션(`genesis.modules`)은 저장소 대신 **공유 호스트 폴더 + 모듈 폴더 + task env**만 bind한다.
- 라이브러리 introspection은 task env만 bind한다.
- 연구 실행기(`experiment.py`)는 후보 스크립트 폴더를 명시적으로 bind한다.

## 시험 (Linux 컨테이너)
- `TestModuleSandboxEscape` 통과. 차단을 확인한 항목: 숨김 경로(저장소 scripts/research/trust/evals, /root, /mnt/c, /run/WSL), 호스트 환경 변수, 모듈 폴더 쓰기, 시스템 쓰기, 네트워크 route, 다른 프로세스, /tmp 실행.
- `probe-sandbox` strong. 전체 시험 76 통과, Table 종단 시험 통과.
- 같은 시험을 변경 전 코드에 돌리면 위 3항목이 탈출로 나타난다. 시험 자체가 결함을 검출함을 확인했다.

## 미검증·잔여 위험
- 사용자 PC의 WSL2에서는 실행하지 않았다.
- seccomp 없음, 커널 공유, RLIMIT_NPROC 미적용(root uid에서 무효)은 기존과 같은 잔여 위험이다.
- GPU 접근을 추가하면 재검증이 필요하다.
