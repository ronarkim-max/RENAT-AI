"""WM-2b data: per-node output features (dense supervision) for the same procedural works as WM-2, base + k single edits,
from ONE Table render per variant (scripts/table/render_nodes.ts), plus the speaker-level 7-feature summary.
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm2n_data.py <out.jsonl> <seed_from> <seed_to> [edits=3]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_data as D  # noqa: E402
from genesis import art_loop  # noqa: E402


def job(seed, edits):
    d = tempfile.mkdtemp(prefix="wm2n-")
    try:
        w = str(Path(d) / "w")
        p = subprocess.run([D.NODE, "scripts/table/random_patch.ts", w, str(seed), str(D.DUR)], capture_output=True, text=True, env=os.environ, timeout=300)
        if p.returncode:
            return {"seed": seed, "ok": False}
        v = art_loop.view(w)
        g = D.graph_of(v)
        ctrls = D.editable(art_loop._numeric_controls(v), g)
        rng = np.random.default_rng(seed + 7)
        opsl = [[]]
        for _ in range(edits):
            if not ctrls:
                break
            nid, pid, v0, lo, hi = ctrls[rng.integers(len(ctrls))]
            nv = float(np.clip(v0 * 2 ** rng.uniform(-2, 2), lo, hi)) if v0 > 0 else float(rng.uniform(lo, min(hi, lo + max(1.0, (hi - lo) * 0.25))))
            opsl.append([{"op": "setParam", "node": nid, "param": pid, "value": round(nv, 6)}])
        Path(d, "b.json").write_text(json.dumps([{"id": i, "ops": o} for i, o in enumerate(opsl)]))
        q = subprocess.run([D.NODE, "scripts/table/render_nodes.ts", w, str(Path(d, "b.json"))], capture_output=True, text=True, env=os.environ, timeout=1800)
        nodes = {}
        for line in q.stdout.splitlines():
            try:
                r = json.loads(line)
                nodes[r["id"]] = r.get("nodes") if r.get("ok") else None
            except ValueError:
                pass
        sounds = D.render_many(w, opsl)
        rows = [{"ops": o, "nodes": nodes.get(i), "sound": s} for i, (o, s) in enumerate(zip(opsl, sounds))]
        return {"seed": seed, "ok": True, "graph": g, "renders": rows}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main(out, a, b, edits=3):
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for s in range(a, b):
            if s not in done:
                f.write(json.dumps(job(s, edits)) + "\n")
                f.flush()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *(int(x) for x in sys.argv[4:5]))
