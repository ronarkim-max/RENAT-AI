# 실험 기록

| ID | 입력·실행 | 확인한 결과 | 한계/다음 |
| --- | --- | --- | --- |
| RI-001-A | 내부 합성 fixture, 디스크 저장 후 같은 프로세스 읽기 | 15개 통과, 기존 결과 S08 | 중단·별도 프로세스 시험 아님 |
| RI-001-B | 동일 fixture, Windows Node, 메모리 재실행 | 15개 통과, 모델 호출 0 | 실제 모델·호스트 미사용 |
| RI-002-A | 기존 지정 노트 네 개, Windows Node | 자체 시험 11개 통과, 두 읽기 결과 동일 | 고정 노트 읽기만, 모델 미사용 |

원본 식별자는 [출처 목록](source-register.md) 참조. 다음 결과는 날짜, 커밋, 버전, 명령, 입력/출력 지문, 실측과 누락을 남긴다.

## Genesis G0 (브랜치 genesis/g0, `python -m genesis g0`, 상세 [G0](genesis/G0.md))
| ID | 입력·실행 | 확인한 결과 | 한계/다음 |
| --- | --- | --- | --- |
| G0-RAI-R001 | A 경쟁/B 독립/C 동시재생 × 5 시나리오, seed 7, 4s | 합 ≤1, A만 영상 수요↑ 시 오디오 grain/s 28→13.3, 90% 반응 0.23s = τ·ln10 | 블라인드 미학 평가 미실행 |
| G0-UCE-002 | 바람→회전체(Betz 검사)→음높이·빛 | 효율 5.8% < 59.3%, physical cp=0.9 거부, artistic 허용, 재실행 동일 | 결합 상관 0.37 약함 |
| G0-EDIT | 보호 구간/undo/redo/4 revision → 별도 프로세스 replay | work·출력 해시 동일 | Table V2 미연동 |
| G0-TINY-0001 | 자체 초기화 MLP, oracle 2160 사례, 400 step CPU 0.64s | 잠금 1440: 1.000 vs 규칙 0.556; probe 0.611 vs 0.333; 스모크·재개 비트 동일 | 천장 효과, 약한 대조군, 창의성 증거 아님 |
| H-G0-01 | 격리 러너, hidden 128 vs 64 | 1.0 vs 1.0 → 기각 | dev 천장으로 판별력 없음 |

## Genesis G1-prep (브랜치 genesis/g1-prep, 상세 [G1-prep](genesis/G1-prep.md))
| ID | 입력·실행 | 확인한 결과 | 한계/다음 |
| --- | --- | --- | --- |
| G1P-BENCH-V2 | 실행 기반 36사례 4 tier, 잠금 | null 0.298 / seq 0.327 / keyword(오염) 0.780 / reference 0.945, 포화 tier 없음 | 인간 미학 미평가 |
| G1P-SEQ-0001 | 자체 트랜스포머 637k, 3000쌍, 1500 step CPU 712s | 같은 분포 유효 100%·일치 57%, V2에서 null과 차이 없음(+0.031 [−0.129, 0.188]) | 표현·원리 전이 실패 |
| G1P-LAT-01 | 동결 CoT 모델: CoT/Soft/Gumbel/LRT/대조군 | CoT 0.986, 즉답 0.129, Soft=Gumbel=CoT(확신 상태 붕괴), LRT 0.111(우연) | 장난감 규모, 대형 재현 필요 |
| G1P-LAT-02 | 불확실 체크포인트 600 step | CoT 0.403 > Soft 0.334 > Gumbel 0.31 | Soft 학습 없는 적용은 손해 |
| G1P-ISO | 네임스페이스 샌드박스 probe | 네트워크·저장소 쓰기·HOME·메모리·PID 모두 차단 | 같은 커널, seccomp 없음 |
| G1P-INDEP | 샌드박스 예측 → 신선 프로세스 채점 | self-test 통과, 이중 채점 동일, 0.3272 일치 | — |
| G1P-WORKS | 작품 9점 MP4/WAV/PLY 렌더 + corpus 28레코드 | 해시 체인 검증, 학습 적격 0(설계 의도) | 블라인드 평가 미실행 |
