"""World-model data for one Table work: random multi-parameter configurations rendered by the Table's own engine,
with the measured sound summary. Used to train a tiny surrogate (params -> sound) that a search can query in
microseconds instead of a 24 s render. The base work is copied per render and never modified.

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/world_data.py <base_work> <out.jsonl> <n> [workers=2] [seed=0]
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_map import summary  # noqa: E402
from genesis import art_loop  # noqa: E402


def sample_config(ctrls, rng) -> list[dict]:
    k = int(rng.integers(1, 7))
    ops = []
    for i in rng.choice(len(ctrls), size=k, replace=False):
        nid, pid, v, lo, hi = ctrls[int(i)]
        if v > 0:
            nv = float(np.clip(v * 2 ** rng.uniform(-2, 2), lo, hi))
        else:
            nv = float(rng.uniform(lo, min(hi, lo + max(1.0, (hi - lo) * 0.25))))
        ops.append({"op": "setParam", "node": nid, "param": pid, "value": round(nv, 6)})
    return ops


def job(args):
    base, ops, idx = args
    d = tempfile.mkdtemp(prefix="wm-")
    try:
        w = str(Path(d) / "work")
        shutil.copytree(base, w)
        r = art_loop.render(w, str(Path(d) / "r.wav"), ops)
        ok = bool(r.get("ok")) and (r.get("commit") or {}).get("ok", False)
        return {"i": idx, "ops": ops, "ok": ok, "lufs": (r.get("loudness") or {}).get("integrated_lufs"),
                "sound": summary(str(Path(d) / "r.wav")) if ok else None}
    except Exception as e:  # noqa: BLE001
        return {"i": idx, "ops": ops, "ok": False, "error": str(e)[:200]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    base, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    ctrls = art_loop._numeric_controls(art_loop.view(base))
    done = set()
    if Path(out).exists():
        done = {json.loads(l)["i"] for l in open(out)}
    tasks = [(base, sample_config(ctrls, rng), i) for i in range(n)]
    tasks = [t for t in tasks if t[2] not in done]
    with Pool(workers) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, tasks):
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
