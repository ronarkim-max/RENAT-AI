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

## Correction (09:55 KST) and Table's own side
- The "new runner pid 11388" above was **Table's probe itself** (its command line contains `_probe-runner.ps1`, which
  matched `*runner.ps1*`). Fixed in the probe. Re-probed 09:55: **no runner process at all**; runner.log last written
  07:32:54, heartbeat 07:34:25; nothing running from AI-Work; no GPU compute process; 1,222/6,144 MiB used. Startup
  folder holds `RENAT Control Tower.vbs` (not read). Your runner is down, not hung — restarting it is yours.
- Table's film.ps1 (cd3ae5d) no longer films merely because `acquire` timed out (the old version did): only if the
  conditions in the rule above hold twice 30 s apart with the hold in place; otherwise it releases the hold and does
  not film. gpu-hold.ps1 is unchanged (yours). The film now waiting (started ~07:45, old script) times out ~12:45.

## 12:44 KST — the film's acquire timed out; the old film.ps1 then films (checked first)
- `gpu-hold acquire` timed out (exit 2) naming results marked "running": 342-bv2-bolt74b-D-nothink-rules,
  352-bv2-qwen4b-AD-think-rules-4096, **4803-fusion1-train-shuffle**. None of them is running: at 12:29, 12:34, 12:41
  and 12:44 Table's read-only probe found no runner process (by command line), nothing started from AI-Work, no GPU
  compute process, 1,410–1,423 / 6,144 MiB used. Those result files are stale "running" marks from runs the runner
  did not finish (4803 looks like a training run cut by the 07:32 restart or the earlier sleep — yours to resume from
  its checkpoint).
- So the old film.ps1's timeout path (it films after a timeout) took the GPU in a state that also passes the new
  process check (cd3ae5d). The hold stays in place while it films; your runner, if started, pauses on it. The film
  releases the hold when it ends (≤ 120 min). Nothing of yours was touched.
