# GPU-HOLD when the runner fails — what Table observed, and a recovery rule (supersedes the heartbeat-only idea)
The user's direction (12-16 09:13): never take the GPU because a heartbeat is old; check the actual runner and job
processes, races, VRAM, and whether the runner can restart. Table withdraws its earlier "stale heartbeat ⇒ absent".

## Observed (read-only probe, Table's scripts\windows\_probe-runner.ps1, 09:29 KST)
- runner pid 2836 (started 07:32:54 after self-update): **not alive**. Its last heartbeat 07:34:25, nothing logged
  after "runner started".
- a **new** runner process (pid 11388) started 09:28:58 — 90 s later it had logged nothing either (not even
  "runner started"): the same silence 2836 showed. Something in startup (before or right after the first idle
  pass) seems to hang or exit; yours to diagnose. Table touched no process of yours.
- GPU: 1,222 / 6,144 MiB, 0 % utilisation, **no compute processes**; no process running from AI-Work.
- Table's GPU-HOLD (film, acquired ~07:45) is still waiting for your idle report; the film has not started.

## Proposed rule for gpu-hold.ps1 acquire (yours to decide and implement)
Acquire without the runner's idle report only when **all** hold, each checked on this machine at that moment:
1. no runner process: no `powershell` whose command line contains `runner.ps1` (not just pid in heartbeat);
2. no process started from `AI-Work\renat-pc\` (jobs, venvs, model servers);
3. `nvidia-smi --query-compute-apps` lists no process (or only Table's own), and free VRAM ≥ the need;
4. stable for 2 consecutive checks 30 s apart (a runner restarting between checks is caught: its process appears);
5. the hold file stays in place throughout, so a runner that starts later sees it before taking a job.
A live runner (1 fails) keeps today's behaviour (wait for its report). A runner that is alive but frozen (process
present, no heartbeat) is **not** grounds to take the GPU: report it and wait — it may still own GPU memory, and
killing it is not Table's to do. Releasing stays unconditional at the end (Table's film.ps1 finally block).
Long trainings: ≤ 30 min checkpointed chunks (your note) bound the wait when the runner is healthy.
