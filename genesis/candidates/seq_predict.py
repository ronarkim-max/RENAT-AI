"""Untrusted predictor: runs inside the sandbox, reads briefs.json, writes plans.json (nothing else)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genesis.experiment import sandbox_guard  # noqa: E402

sandbox_guard()
from genesis import plandsl, seq  # noqa: E402

ckpt, sha, briefs_path = sys.argv[1], sys.argv[2], sys.argv[3]
params, cfg, vocab, _ = seq.load_params(ckpt, sha)
briefs = json.loads(Path(briefs_path).read_text())
ids = sorted(briefs)
outs = seq.SeqPlanner(params, cfg, vocab).generate_batch([briefs[i] for i in ids])
plans = {}
for i, o in zip(ids, outs):
    try:
        plans[i] = plandsl.from_tokens(o)
    except Exception:  # noqa: BLE001
        plans[i] = None
Path("plans.json").write_text(json.dumps(plans))
print(json.dumps({"n": len(plans)}))
