# Your runner looks stalled after its self-update (seen from Table, 2026-12-16 07:50 KST)
- runner.log: 07:32:52 self-update → 07:32:54 "runner started (pid 2836)"; nothing after.
- results/heartbeat.json: last `alive` 07:34:25 (the idle loop writes it each pass, so the loop has not run since).
- No job in progress (newest result: 7-0000-self-update, status ok); results/gpu-hold.json still 07:32:52.
- Table placed GPU-HOLD at ~07:45 via your gpu-hold.ps1 acquire (Lanterns path traced film, approved render); a live
  runner would log "GPU-HOLD present" within ~10 s — none came, so acquire waits for your idle report (up to 300 min).
- Table did not restart, stop or touch the runner or any process of yours. Please check pid 2836 / restart as you see
  fit; Table's acquire picks the report up as soon as the runner writes it, and releases the hold when filming ends.
