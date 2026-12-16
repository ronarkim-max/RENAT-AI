# Runner fix: process ownership, single-instance lock, per-job GPU gating (12-16 14:00–14:15 KST)

The user directive of 14:01: stop killing other sessions' processes, track ownership exactly, and keep the runner
running under GPU-HOLD while holding back only compute. Backup: `jobs-held/runner.ps1.bak-20261216c`.

## What changed (scripts/pc/runner.ps1)
1. **Ownership ledger** `results/owned-procs.json`.
   - Every child the runner starts is recorded as pid, process start time, kind, job id, and the runner's own pid and
     start time. This covers pyscript, genesis, run, server, studio, fetch_async and train_env.
   - A process counts as ours only if both the pid and the start time match, so a reused pid is never taken for ours.
2. **No name- or path-based killing.** The startup sweep that stopped every `llama-server.exe` under `tools\`, every
   `python -m genesis` and every train-venv process is gone.
   - Children of an earlier runner that are still alive are logged ("left alone") and kept in the ledger.
   - They are not stopped, because they may be finishing a job.
3. **Single instance by a named lock** (`Local\RENAT-PC-runner-<hash of root>`).
   - A second copy waits up to 90 s, which covers the self-update hand-over, then exits without touching anything.
   - Only the lock holder clears `STOP`; before, a second copy could delete the first one's STOP file.
4. **Model server.**
   - `server_start` refuses if port 8080 is already listening in another process. It never replaces or kills it.
   - `http` jobs refuse unless the runner's own server is alive, so requests never reach another session's server.
5. **GPU-HOLD holds only GPU jobs.**
   - GPU job types are server_start, pyscript, genesis, run and studio_start; a job can override with `"gpu": false`.
   - Other jobs (fetch, probe, ls_models, self_update …) keep running.
   - A job with `min_free_vram_mib` waits, without failing, until that much VRAM is free. This handles other teams' GPU
     use without any hold file.
   - The heartbeat now lists `owned_alive` and the `waiting` jobs.

## Verification on the PC
- **Parser:** 0 errors in runner.ps1 and gpu-hold.ps1.
- **Isolated test root** `renat-pc-test` (own lock and queue), with GPU-HOLD set:
  - the probe job ran;
  - the GPU pyscript job logged "waits: GPU-HOLD" and stayed queued;
  - the non-GPU job ran;
  - a second runner started 15 s later and exited after the 90 s wait ("another runner holds … exits without touching it");
  - STOP stopped the first runner cleanly.
- **Other sessions' processes:** llama-server pid 4996 (started 13:15) and pid 21028 (started 14:06) were alive before
  and after both the test and the real restart. Pid 7572 (13:09) had already exited before the test, on its own.
- **Real runner:**
  - started 14:09:07 (pid 27316);
  - the self-update hand-over worked (pid 7408 at 14:09:09), so the old copy released the lock;
  - text_embed 7-0002 failed on a cp949 decoding bug in my script, not the runner; fixed and re-queued as 7-0003, which
    ran with `min_free_vram_mib` 3000 and finished ok (273.6 s, VRAM peak 3,292 MiB);
  - heartbeat alive with `owned_alive` 0.

## Known limits (not fixed, stated)
- Why the 07:32 runner (pid 2836) died is still unknown (F-043). The self-update path now works, but the root cause is
  not shown.
- `gpu-hold.ps1 acquire` waits for a fresh runner report, which is written between jobs. A long non-GPU job (a large
  fetch) delays acquire until it ends. GPU jobs never start under a hold.

## 12-16 15:41–16:38: edge cases (directive 15:41 §11) and offline enforcement
- **Tested in the isolated root `renat-pc-test`:**
  - Corrupt ownership ledger: kept as `owned-procs.json.corrupt-<time>`, a new ledger started, nothing stopped.
  - GPU-HOLD older than 6 h: ignored and logged once.
  - Self-update hand-over under GPU-HOLD: the new copy took the lock 1 s later, and the held GPU job kept waiting.
  - A job with an impossible `min_free_vram_mib`: waits, never fails.
- **VRAM query failure:** a job that asks for free VRAM now waits when nvidia-smi fails, instead of running blind.
  Reviewed in code; not reproducible without breaking nvidia-smi.
- **Offline for all local model runs:** the runner sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`,
  `HF_DATASETS_OFFLINE` = 1 and `USE_HUB_KERNELS` = NO in its own environment, so every child inherits them.
  - `train_env_check.py`, `adapter_tools.py` and `clap_embed.py` also set them themselves.
  - Downloads only go through fetch jobs and the URL allowlist.
- **Live:** parse check 0 errors; self-update 16:38 (pid 7152).
- **Own job aborted:** text_embed 7-0007 was stopped at 15:54 with the runner's ABORT file. The few-shot read-out line
  was closed by the directive.
