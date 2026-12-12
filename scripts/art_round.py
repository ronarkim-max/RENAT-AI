"""A2 orchestration where renders run in the cloud workspace (the Table's Python LCE modules need its Linux isolation;
the Windows PC rendered silence, recorded) and critics run on the PC. One call = apply a critique for round k, render,
measure, and write the next round's messages.
  RENAT_TABLE_DIR=... python3 scripts/art_round.py <cond_dir> <critique.json> <k> <next_msgs.json>"""
import json
import sys
from pathlib import Path

from genesis import art_loop, sense, table_digest

CKPT = "/tmp/aes/checkpoint.pt"
cond, crit_path, k, nxt = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
intent = Path("research/genesis/art-2026-12-12/intent-piece2.txt").read_text().strip()
log = json.loads((cond / "log.json").read_text())
c = json.loads(Path(crit_path).read_text(encoding="utf-8"))
entry = {"round": k, "critic_s": c.get("s"), "critic_usage": c.get("usage"), "cli_calls": c.get("cli_calls")}
if "error" in c:
    entry["error"] = c["error"]
    rr = art_loop.render(str(cond / "work"), str(cond / f"r{k}.wav"))
else:
    crit = c["critique"]
    entry.update(critique=crit["critique"], ops=crit["ops"])
    rr = art_loop.render(str(cond / "work"), str(cond / f"r{k}.wav"), crit["ops"] or None)
st, meta = sense.digest(str(cond / f"r{k}.wav"), rr.get("loudness"), CKPT)
entry.update(render=rr, commit=rr.get("commit"), sense=meta, objective=art_loop.objective(meta))
log["rounds"].append(entry)
(cond / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
v = art_loop.view(str(cond / "work"))
msgs = art_loop.critic_messages(intent, table_digest.digest(v, kinds=True), st, log["rounds"][1:])
Path(nxt).write_text(json.dumps({"messages": msgs, "schema": art_loop.typed_schema(v)}, ensure_ascii=False))
print(json.dumps({"round": k, "commit": (rr.get("commit") or {}), "objective": entry["objective"]}))
print(st)
