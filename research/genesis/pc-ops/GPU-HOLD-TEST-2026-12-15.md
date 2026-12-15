# GPU-HOLD live test with the Table team (12-15 13:23–13:56 KST)
`tools/gpu-hold-test.bat` (on the PC): acquire → status → 20 s → release.

| Time | Event | GPU memory | Utilization |
|---|---|---|---|
| 13:23:06 | acquire starts. AI job `6-4807r` (FUSION N eval) is running and is not killed. | 4,577 / 6,144 MiB | 34 % |
| 13:56:01 | job ends; the runner logs "GPU-HOLD present: queue paused"; no new job starts | — | — |
| 13:56:14 | acquire returns (exit 0, waited 33.1 min); the runner reports idle, 0 child processes | **823 / 6,144 MiB** (desktop baseline) | 0 % |
| 13:56:16 | release | — | — |
| 13:56:22 | the runner logs "GPU-HOLD released"; the next job `6-4807s` starts | — | — |

- Verified: the queue pauses, the running job is never killed, VRAM returns to the desktop baseline (no resident model server), and the queue resumes on release.
- Limit: a long AI job (e.g. a 4 h training) still makes the Table team wait up to its end. Preemption would mean killing jobs, which the user forbids.
  - Mitigation, to agree with Table: split long trainings into checkpointed chunks of ≤ 30 min (fusion_train resume), so a hold waits at most one chunk. Not implemented yet.
- Privacy: the first report listed the PC's desktop GPU apps by name. The runner now reports only a count (takes effect at the next self-update); the test log is redacted.
- Table side: proposal branch `claude/ai-gpu-hold` (film.ps1 calls acquire before filming and release after).

# 12-15 → 12-16 overnight stop: what the records show (F-042)
- **The PC was put to sleep, not restarted.** From the Windows System log:
  - 23:20:52 event 1074 (User32): a power action was started by `StartMenuExperienceHost.exe` under the `User` account, i.e. from the Start menu.
  - 23:20:58 event 42 (Kernel-Power): entering sleep, reason "Application API".
  - 07:19:48 event 1 (Power-Troubleshooter): returned from the low-power state.
  - Last boot time is still 12-15 01:29.
  - Who or what chose Sleep from the Start menu cannot be told from these records; not recorded as fact.
- At sleep, CAND job `6-4904` (benchD over the local model server) was in progress. After wake there was no runner process and no model server; nothing in the logs says why they ended.
- 07:26 the runner was relaunched (only one runner process was found: pid 30164).
  - The 4904 job file was still in the queue, so it re-ran. The model server was gone, so 4904–4924 (21 jobs) each failed within 3 s.
  - The runner logged them `ok` because it did not check exit codes: **F-042 cascade**.
- **Recovery:**
  - Queue paused with GPU-HOLD. The CAND queue (225 jobs) was moved, not deleted, to `jobs-held/cand-2026-12-16/`.
  - The 21 invalid runs keep their result files and are copied as `RERUN-*` for requeue.
  - Runner update (self-update 07:32, single runner pid 2836):
    - a non-zero exit is now status `failed`;
    - **cascade guard**: 3 fast (< 30 s) failures in a row write `PAUSED-CASCADE` and pause the queue until the file is removed.
  - Parse check: 0 errors.
- **Not solved:** a user-initiated sleep cannot be blocked by the runner (Set-Awake covers idle sleep only). Long jobs must checkpoint so a sleep costs at most one chunk. See the checkpoint plan below.
