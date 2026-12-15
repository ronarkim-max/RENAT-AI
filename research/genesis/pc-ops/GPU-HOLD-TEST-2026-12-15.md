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
