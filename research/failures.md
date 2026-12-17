# 실패와 검증 공백

| ID | 종류 | 증거 | 다음 |
| --- | --- | --- | --- |
| F-001 | 이전 결과 주장 범위 제한 | 같은 프로세스 디스크 복구는 별도 실행 재시작을 입증하지 않음 | 독립 프로세스와 중단 기록 시험 |
| F-002 | 미검증 | 실제 모델, 렌더러, Renat Table 통합 결과 없음 | 창작 과제 및 실제 모델 평가 준비 |
| F-003 | 하네스 결함(수정됨) | LCE-001 synth-v0 프롬프트의 잘못된 주석, v1 self-test 형식 처리, v2 실패 메시지 관측값 부재 | v3 고정 후 재측정 |
| F-004 | 실행 환경 | 컨테이너 llama-server cgroup OOM(4슬롯×16k ctx, RSS 6.2 GB) | `-np 1`·작은 ctx |
| F-005 | 모델/하네스 미분리 | 두 로컬 모델 Bench V2 < null. 원인: 형식·id·경로 오류, 잠금 컴파일러 미연결 입력 KeyError | A~F 조건 분리, V2.1 결함은 별도 승인 |
| F-006 | 격리 공백 | Windows에 OS 격리 없음 → PC GPU로 AI 생성 코드 검증 불가. Cowork VM은 장시간 프로세스 불가 | Table WSL2 격리 재사용 검토 |
| F-007 | 설정 | Bolt thinking은 `--reasoning-budget 0`으로 꺼지지 않음 | 요청별 `enable_thinking=false`(반영됨) |
| F-008 | 보안(수정됨) | 기존 Genesis 샌드박스: AI 생성 모듈이 저장소 전체 읽기, /usr 쓰기, /tmp 실행 가능 | ro-root+chroot로 수정, 적대적 시험 상시화 |
| F-009 | 실행 환경(원인 확인) | llama.cpp 기본 `--cache-ram 8192`로 8 GB 컨테이너 OOM | `--cache-ram 0` |
| F-010 | 운영 | PC 실행기가 장시간 후 genesis 작업을 즉시 종료(출력 없음) | 재시작으로 해소, 원인 미확인 |
| F-011 | 운영자 실수 | 통과 모듈 작업 폴더 삭제 | 레지스트리 사본 복구, 해시 일치 |
| F-012 | 평가기 예외 | 잠금 bench.py `envelopes()`/`_smooth`가 "object too deep" 예외로 실행 전체를 중단(Bolt D 44분 손실) | `run_guarded`가 사례별 무효 0점 처리. grader는 불변이고 V2.1 수정 후보 |
| F-013 | 하네스 누출 | skeleton 예시 포트명 `x`/`y`가 모델 출력에 복사됨(4회) | synth-v4 자리표시자 + 선언 포트 피드백(78a562f). v0에서 검증 중 |
| F-014 | PC 실행기 정지 | 342 실행 중 00:29 이후 로그 정지. 2시간 timeout도 동작하지 않음 | 원인 미확인. 실행기 재시작 필요(사용자 승인 대기) |
| F-016 | PC 작업 정지(재발) | 352(Qwen thinking+rules 4096) 시작 1분 뒤 07:56에 llama-server 로그가 생성 중간에서 멈춤. 342와 같은 양상 | 가설: PC 절전 → CUDA 컨텍스트 정지, Stopwatch가 절전 시간을 세지 않아 timeout도 안 걸림. 실행기에 작업 중 절전 방지 추가(커밋됨, 배포는 사용자 승인 대기) |
| F-017 | 학습 메모리 | 6 GB 첫 스모크 VRAM 7.28 GB(WDDM 넘침) | fp32 임베딩 확대 제거, 비전 타워 제거, 청크 손실 → 3.9 GB |
| F-018 | 학습 효과 없음 | T1 1회차 잠금 V2 개선 미입증, 보류 세트 악화 | 데이터 편중과 소량. 절차적 커리큘럼으로 전환 |
| F-019 | 환경 | pip가 PyPI CPU torch를 고름, Windows에 cu130 2.15 없음, hub kernel(fla)이 triton을 요구 | torch 2.14.1+cu130 고정, USE_HUB_KERNELS=NO, HF_HUB_OFFLINE=1 |
| F-020 | PC 실행기 자식 프로세스 시작 실패 | 5시간 학습 뒤 모든 자식 프로세스가 0xC0000142(DLL 초기화 실패)로 즉시 종료. 평가 8건이 빈 결과 | 실행기를 재시작하니 해소. 원인 미확인(데스크톱 힙 추정). 장시간 작업 뒤 실행기 재시작을 절차로 둔다 |
| F-021 | 커널 | fla 0.6.1 역전파 커널이 공유 메모리 72 KB를 요구(Turing 64 KB). num_stages=1로도 해결 안 됨 | torch 참조 구현 사용(시퀀스당 약 45초) |
| F-022 | llama-server 생성 중 정지 | T2 B 조건 평가 중 서버 로그가 작업 하나를 시작한 뒤 진행 없이 멈춤. 클라이언트는 실행기의 2시간 작업 제한까지 대기 | 원인 미확인. 실행기에 ABORT 파일(현재 작업·서버 종료) 추가. B는 재측정 |
| F-023 | 학습 프로세스 소멸(체크포인트 없음) | T1e 학습이 step 61/70(4.6시간)에서 실행기와 함께 사라짐. 같은 시각 Claude 데스크톱 앱이 재시작됨(pid 변경). 실행기를 agent-desktop으로 띄워 앱의 프로세스 트리에 속했던 것으로 추정 | 학습기에 10 step마다 체크포인트와 자동 재개 추가(CPU 시험에서 재개 결과가 비트 단위로 같음). T1e 처음부터 재시작 |
| F-015 | 컨테이너 재시작 | 01:08 컨테이너 재시작으로 v4 개발 세트 실행 소실 | 06:37 재실행 |

이 항목은 제품 오류 발생 보고가 아니라 측정 공백이다. 실제 실패가 나오면 재현 명령·관찰·원인 가설·패치·독립 재검증을 별도 기록한다.
| F-024 | runner 대기열 스냅숏 | runner는 순회를 시작할 때 작업 목록을 고정한다. 순회 중에 추가한 작업은 다음 순회 때까지 실행되지 않는다(39129, 39185–391891). | 급한 작업은 self-update 직전에 넣는다. 원인 기록 |
| F-025 | 설명 자리표시자 복사 | CPS 설명의 `<from>`, `a.out_port`를 4B 모델이 글자 그대로 씀 | 표기는 학습과 함께 도입(T1b-CPS) |
| F-026 | 잠금 V2 실행이 수십 분 멈춤 (12-12 Q8_0 두 번, F-022과 같은 증상일 가능성) | 모델이 gray_scott에 아주 큰 격자 크기나 단계 수를 넣으면, 채점용 실행(world)이 크기² × 단계 × 300프레임 계산을 하고 프레임 배열로 메모리를 소진한다. 서버 로그는 멈추고 작업은 끝나지 않는다. | 하네스에 계산 예산을 추가했다(`__main__` bench: 4e9 셀 갱신, 1.5GB 프레임 초과 시 실행 전에 무효로 처리). 잠금 grader는 바꾸지 않았다. 이후 모든 실행에 같은 규칙이 적용된다. 원인 확정은 다음 재현에서 한다. |
| F-027 | PC(Windows)에서 Table 렌더가 무음(−240dB) | Table의 Python LCE 모듈 실행에는 Linux 격리(linux-ns)가 필요하다. Windows에서는 모듈이 실행되지 않아 출력이 0이 된다. 이 무음을 받은 비평 모델이 "의도된 침묵"이라고 판단했다. | 렌더는 클라우드 작업 공간(Linux)에서 하고, 비평만 PC에서 한다. 무음 결과는 `*.SILENT-RENDER-INVALID`로 보존했다. |
| F-028 | The t3v3 LoRA cannot load onto this project's 4B quant GGUFs (12-12 Q8_0) | `LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model`. The quant chain is converted from the official HF repo with convert_hf_to_gguf (b12977), and its tensor names differ from the earlier base GGUF the LoRA was trained against (qwen4b/Qwen3.5-4B-Q4_K_M). As a result, every law-eval-t3v3 measurement in the quant Pareto fails within 3 s. | Base quant measurements (ppl, speed, Bench D, probe2) are still valid. Not fixed yet: the adapter axis is moving to the 9B decision (neural-2026-12-12/PREREG-9B.md). If needed, check the tensor-name mapping and regenerate the LoRA against the matching base. |
| F-029 | 4B critic gave an invalid edit and misread the senses (A2 C-renat r1) | Valid JSON, but it used the input port `a` of `vca` as a parameter. It called −14.67 LUFS "very quiet" and judged every observation "intended". | Typed ops schema (only existing editable pairs) from the next round, applied to both critics. Every r2 edit was valid. The misreading stays as a neural-perception limit (see PREREG-9B). |
| F-030 | fetch_finalize reports "curl exit" with an empty code (12-12, 9B shards) | Start-Process -PassThru process objects don't fill ExitCode unless the handle is kept. Every finalize treats a normal completion as an error. | The repo runner keeps `$cp.Handle`, and a null code defers to the sha256 check. Until then, check sha256 directly from the VM: shards 1/2/4 OK. Shard 3 mismatched once; after re-downloading, both the new copy and the original (`.bad`) match 7ec36ba3. The first mismatch was most likely a hash taken before the write finished (or a stale mount cache read). Lesson: take the hash after the process has finished. |
| F-028 cause | Root cause found (12-12 22:45) | In linear-attention layers, b12977 convert_hf_to_gguf fuses attn_qkv+attn_gate and ssm_beta+ssm_alpha by concatenating rows (conversion/qwen.py `_merge_shared_input`). convert_lora_to_gguf skips the merge for LoRA tensors, so the names don't match; it is an upstream mismatch. | `scripts/lora_fuse_qwen35.py` turns them into a block LoRA (rank 2r, B×2 to compensate llama.cpp's per-tensor alpha/rank). Numerically exact (max diff 3e-11). Live load and law-eval check queued in jobs 3980–3987. |
| F-028 resolved | Fused-adapter conversion verified + new failure found (12-13) | Our Q8_0 + fused t3v3: law 0.867/15. Our Q3/Q4 (imatrix) fused or unfused: 0/60. The cause is low-bit quantization of attention/linear-attention projections (OFF keeps them Q8_0). | Quantization verdicts include adapter survival. Uniform Q3_K_M candidate withdrawn. MIX8 recipe being measured. |
| F-031 | 12-13 | VS5 proposals all failed the grammar check: the model added a `"p"` (probability) field the strict v3 key check rejects | Measured after stripping only `p`; verdict unchanged (VS rejected). Any future VS prompt must ask for probabilities outside the law object |
| F-032 | 12-13 | WM-3 student training (4300) stopped immediately: `qlora_train.py` rejects rows without `provenance.curator` (data-provenance gate). The following convert, server and obs-edit jobs all failed in a chain | Added `curator: table-render-verified` to wm3_build sft, re-queued as 4350–4399. Lesson: run a dry-run (e.g. `--max-seqs 1`) before chained jobs |
| F-033 | 12-14 | WM-3 student: at `--seq 1024`, qlora_train silently drops long rows, so only 98 of 289 rows (34%) were trained (log `"kept": 98`). Short-digest works were over-represented | Act representation (4× shorter); before training, run `--dry-run` and check kept rows; treat kept/encoded < 0.9 as a stop condition |
| F-034 | 12-14 | After several CUDA OOM / driver-error crashes in a row, every python child the PC runner started failed at once with exit 0xC0000142 (DLL init failed; probe nvidia-smi also failed). Also: `PYTORCH_CUDA_ALLOC_CONF` (expandable_segments / max_split_size_mb) broke weight loading on this Windows driver with "Failed to create GPU mapping" | `self_update` (runner restart) recovers. Allocator setting removed; instead `empty_cache` per sequence + CPU-compute for the per-layer embedding. Next: when children fail repeatedly, restart the runner automatically |

## F-035 (12-14): an editing LoRA erodes composition ability
- The WM-3b Gemma LoRA (editing skill) dropped locked V2 T from 0.471 to 0.409 (−0.062), beyond the −0.05 allowance. general_v2 was fine (−0.8 points).
- Lesson: an adapter trained on a single skill must not be merged into the main model. Separate adapters per task (routing), or train with mixed T data in the next run.

## F-036 (12-14 18:24): a training OOM cascaded through the queue
- FUSION-1 run R hit CUDA OOM at step 2: 12.4 GiB allocated against 6 GB physical; WDDM shared-memory over-commit.
  - Cause: `fusion_train.py` never called `model.train()`, so gradient checkpointing (active only in train mode) was off and every layer's activations were kept.
  - Same code-review gap as F-033: I checked revision pinning, data accounting and softcap but missed train mode.
- The runner moves on even after a failure. Within 45 minutes, about 90 dependent jobs had run and failed quickly:
  - the S/N/Z training runs (same OOM);
  - every evaluation (no adapter);
  - the MERGE-1 servers (my `--lora-scaled FNAME SCALE` argument; the real syntax is `FNAME:SCALE`, and the `D:` drive colon makes it awkward → switched to a GGUF copy with only `adapter.lora.alpha` changed, 16 → 8 / 12);
  - candidate finalize (downloads not finished yet).
- No GPU resources wasted and no records lost (the failures stay in results). Pending jobs were held, then requeued with the fixes.
- Lessons:
  1. Smoke-test a new GPU training script with a ~3-step job before chaining dependent jobs.
  2. Check `--help` syntax for new server flags, or test with a dry server_start.
  3. Do not number dependent jobs right after a long job before it is verified.

## F-037 (12-14 20:30): two torch trainings at once on 2 cores thrash about 30–90×
- REC-1 R and F trained concurrently with 2 threads each: an epoch went from 10 s to 865 s. Fixed by stopping F, letting R finish, then training F alone (325 s for 30 epochs).
- Lesson: in the sandbox, CPU torch jobs run sequentially (render-only jobs can run side by side).

## F-038 (12-14 23:31): FUSION-1 evaluation failed to load the adapter
- `PeftModel.from_pretrained` re-dispatches with accelerate and fails on the hand-placed CPU embedding tables ("We need an offload_dir"). 4801 and 4802 failed within a minute each.
- Fix: rebuild the LoRA with the same config as training (`get_peft_model`), then `set_peft_model_state_dict` with safetensors directly; abort on key mismatch. Requeued as 4803a/b after S training.
- Lesson (repeat of F-036): the eval path was never smoke-tested either. A new script needs both train and eval tested as a short job.

## F-039 (12-15 00:38–02:00): the PC runner died silently and FUSION-1 S training stopped
- The S training output stopped at 00:38 (step 10/40). At 01:48 the ABORT file was not consumed, and the runner's console window was not in agent-desktop's window list → the runner process (and the job process it started) had ended. Cause unknown: host event or a closed window; no record.
- Relaunched `start-runner.bat` with agent-desktop at 02:00. The job file with a "running" result was skipped, so it was requeued as `4803c-fusion1-train-shuffle`.
- About 1.5 h of GPU time lost. Lesson: when monitoring, check not only the last log line but also how long it has been since the job's output file last changed, so a hang (> 2× the step interval) is caught early.

## F-040 (12-15 07:25): F-034 recurred — after a long training, every child process exits with 0xC0000142
- The S training finished normally (40 steps, done). From the next job on, every python and llama-server child exited within 0.5 s with -1073741502 (0xC0000142).
- In 9 minutes the queue burned through 4804–4811 (the rest of FUSION-1) and 4900–5052 (CAND-1). No GPU time was lost, and no records were lost (failures preserved).
- **Recovery:** the queue was held, the runner restarted with `self_update` (same as before), and the failed and pending jobs requeued under a `6-` prefix (258 jobs). The first evaluation is confirmed running normally.
- Lesson: this happens after long training sessions on the WDDM / Windows host (2 occurrences).
  - **Proposal (not applied; it changes runner.ps1):** when 3 consecutive jobs end in under 2 s with the same exit code, have the runner restart itself and requeue them automatically.
  - For now, monitoring checks for "fast consecutive ok" right after long jobs.

## F-041 (12-15 13:16) A CLAP batch run lost 21 minutes of work on a single bad file, and the runner logged it as "ok"
- **What happened:** `6-4806u-clap-sens2` (4,704 WAV) hit `ZeroDivisionError` in the CLAP feature extractor on one waveform of zero length and exited 1. Every embedding up to that point was lost, because the script wrote its output only at the end. The runner log says `ok`; the failure is visible only as `result.exit = 1`.
- **Fix:**
  - `clap_embed.py` now catches errors per file (recorded under `errors`), refuses clips shorter than 0.1 s, and checkpoints every 500 files.
  - Re-queued as `6-4807s-clap-sens2b`.
- **Lesson:** any batch job longer than a few minutes must checkpoint and handle errors per item. When reading runner results, check `result.exit`, not only the log status.

## F-043. PC runner stopped silently after the 07:32 self-update (12-16; found 13:15)
- **Observed:**
  - `runner.log` ends at `07:32:54 runner started ... (pid 2836)`.
  - `results/heartbeat.json` last says `alive 07:34:25`, and pid 2836 is no longer in the process list (13:12 check).
  - Jobs `7-0001-self-update` and `7-0002-text-embed-emb`, queued at ~13:12, were not picked up.
  - The summary written at 12:50 called the runner "idle". That was read from the log and was wrong: it had already been
    dead for about 5 hours.
- **Not established:** why pid 2836 exited. No error line was written. The cause is not recorded as fact.
- **Also observed:** a `llama-server.exe` from `renat-pc\tools\llama` (Qwen3.5-4B + t3v3 LoRA) started at 13:09:50.
  Its parent is a `powershell.exe` (pid 31720, started 13:09:49) that is not the runner. It belongs to another session
  on the PC.
- **Decision:** the runner was **not restarted**. Its startup code stops any `llama-server.exe` under `renat-pc\tools`
  as stale (runner.ps1 l.255–258), so a restart would force-kill that other session's server. That would break the
  instruction "진행 중인 작업을 강제 종료하지 마라". The user must decide, after that session is done.
- **Lesson:** "idle" must be checked as heartbeat age, not inferred from the last log line. The runner's stale-process
  sweep should only stop processes the runner itself started; this is a proposed fix and is not applied yet.

## F-044. INV-7 expert iteration was underpowered; single-model scores hid training-seed variance (12-16 20:00)
- **What happened:** INV4-r1 (after practice) solved 1/8 against r0's 5/8.
- **Cause:** retraining on identical data with other seeds gives 5–11 of 40 tries against r0's 11. Practice added only
  20 target-combination rows, and the test set was 8 combinations.
- **Rule from now on:** model-versus-model law claims use at least 3 training seeds and several search seeds.
  Re-check the INV-6 vs INV-4 margin that way.
- Record: `inv4-2026-12-16/RESULTS-INV7.md`.

## F-045 (12-17 07:40) REV-1 B: ACE pieces not re-identifiable from their reconstruction
- **Prereg:** the RENAT reconstruction (Demucs stems, Basic Pitch notes, RENAT instruments) of each ACE piece is closer to
  its own original than to every other ACE piece, in ≥5/6.
- **Result:** 2/6. The random-instrument control got 3/6. An unrelated CREATE-5 piece is as close to the originals as
  the reconstructions are.
- **Cause (supported by REV-1 A):**
  - transcription recovers only about 1 in 7 notes even on RENAT's own audio (F1 0.144);
  - RENAT's instrument pool cannot reach ACE timbres (most roles became pad or bell).
- **Rule:**
  - do not stack a reconstruction claim on a transcription channel that has not been calibrated on the target timbre class;
  - test structure (notes/onsets) and timbre separately.
- Record: RENAT-AI `research/genesis/rev-2026-12-17/RESULTS-REV1.md`.

## F-046 (12-17) REV-2a: structure channel alone does not identify ACE pieces
- Result: 3/6 identified (prereg ≥5/6); the random-instrument arm scored 4/6.
- The chroma+onset descriptors of the reconstructions carry only weak identity, consistent with transcription F1 0.14.

## F-047 (12-17) REV-2b: timbre inversion fits stems but not pieces
- Stem fits improved in 24 of 24 role fits, but piece identification was 1/6 and mean d(own) 0.220 vs 0.210.
- Rule: a local proxy (a solo-demo match per instrument) is not evidence for a global property (piece identity);
  test the global measure before investing in the local one.
- Record: RENAT-AI `research/genesis/rev-2026-12-17/RESULTS-REV2.md`.

## F-048 (12-17) REV-3 prereg defect: remix criterion on silent stems
- "Every stem ≥ 10 dB SI-SDR" counted near-silent stems (vocals at −54 to −67 dB), so the test was formally not
  met although every audible stem scored 15.8–35.4 dB.
- **Rule:** any per-stem or per-role criterion must exclude components below an energy floor that is fixed in the
  prereg (e.g. −45 dBFS).

## F-049 (12-17) REV-4: recovered production layer is not enough
- Identification was C5 4/6 (REV-1: 3/6) and ACE 2/6 (REV-1: 2/6); the prereg needed ≥5/6 on each.
- The drum pattern was recovered well (hat up to 0.99). Brightness was not (ρ ≈ 0.2).
- On ACE the binding limit is RENAT's own sound-making capacity, not analysis.
- **Rule:** stop a reconstruction line once the true-channel ceiling shows that the remaining gap sits in the renderer;
  invest in the generator instead.

## F-050 (12-17) AMT ran with silently wrong attention (SDPA) and produced near-random music
- **Symptoms:**
  - 20–30 events per 30 s;
  - random instruments, durations near the maximum;
  - fp16 tokens invalid (an assert in convert).
- **Cause:**
  - With transformers 4.46 the GPT-2 SDPA path ignores `scale_attn_by_inverse_layer_idx=True`.
  - The diag NLL on PDMX MIDI was 5–11 nats/token with SDPA vs 0.35–1.55 with eager attention.
  - The weights themselves loaded correctly. The untied `token_out_embeddings` key is None, so the head is tied.
- **Rule:** after loading any external model under a newer framework than the upstream pin, run a likelihood
  sanity check on real data before generating. Do not judge an absorbed model on outputs alone.
- **Also:** the runner's cascade guard paused the queue after 3 fast failures. It was resumed by moving
  PAUSED-CASCADE to _to_delete/ (no delete).

## F-051 (12-17) ARR-2: copy heads improve likelihood but not the return structure of samples
- Test bits fell 10.7% and OOD bits 13%.
- The sampled lag-4/8 self-similarity gap shrank only 3.5% / 9% (needed 50%).
- **Rule:** structural properties of *generated* output must be targeted by the generation procedure, here a joint
  bar-repeat decision or hierarchical planning. Likelihood gains do not imply them.

## F-052 (12-17) ARR-3: a joint whole-bar repeat decision overshoots return structure
- Test bits 3.0859 (−5.8% vs ARR-2) and OOD bits 2.6520 were met; the copy rate (0.1%) was met.
- Sampled self-similarity overshoots real by about 1.5×: lag 4 0.168 vs 0.115, lag 8 0.117 vs 0.071. The gap shrank
  only 36% at lag 4 and 0% at lag 8 (50% needed), so the primary is **NOT MET**.
- Suspected, untested: the auxiliary BCE inflates π, and repeat flags chain repeats during free sampling.
- **Rule:** after adding a structural decision, calibrate its rate to the data before judging structure.
- Record: RENAT-AI arr-2026-12-17/RESULTS-ARR3.md (subagent run, job 9-1001).

## F-053 (12-17) XMED-1: ALIFE-2's model-guided goal search does not transfer to law composition
- G/ME was 1.051 (4/5); 1.10 was needed. G also lost to MAP-Elites with 2-field mutation (0.944) and to its own
  no-model ablation (0.954).
- The abstraction stays Lenia-specific. Record: xmedia-2026-12-17/RESULTS-XMED1.md.
