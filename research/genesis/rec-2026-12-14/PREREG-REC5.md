# REC-5 prereg: voice-targeted edits where topology determines the answer (12-15 01:45, before measurement)
The REC-2 ablation showed the graph contributed nothing. The cause: that task does not need the graph. REC-5 makes topology determine the answer **by construction**.
- **Task:** a 2–3-voice work. The goal names a voice only by "the voice going into vmix.in*k*", with target values (2 features) for that voice's solo render (other voices muted with vmix gains). Success:
  - the target voice reaches the goal (same tolerances as REC-2, level ±2 dB);
  - **the other voices' solo renders stay the same** (level ±1 dB, brightness ±10%).
- **Why topology is needed:** which processor or source belongs to the voice is known only from the **path** feeding the in*k* port. The same module/parameter can exist in another voice.
- **Data:** works 15000–15499 (train) and 15500–15599 (validation), 16 single-parameter edits each × solo renders of every voice; HER relabeling.
- **Test:** new works 16000–16099, up to 3 goals per work, hidden edits not stored.
- **Arms (same data, 20 epochs, top-1):**
  - **PORT:** port-typed message passing (source and destination port embeddings in both directions) + a port flag on the target.
  - **NOPORT:** the same graph without port embeddings.
  - **LOCAL:** no connections.
  - B-dir: average effect; Random.
- **Verdict:**
  - **Topology intelligence confirmed:** PORT > LOCAL **and** PORT > B-dir, McNemar p < 0.05.
  - **Port representation needed:** PORT > NOPORT, p < 0.05.
  - Otherwise rejected.
