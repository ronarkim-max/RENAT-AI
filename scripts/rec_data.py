"""REC-1 data: hindsight-labelled single-parameter edits on fresh works (no test/holdout seeds).
Per work: base render + K single-parameter edits at fixed bins (factor 2^b, b in {-2,-1,+1,+2}; additive fractions when
v0 <= 0). Every edit is labelled for every intent with the WM-3 judge against the base (hindsight relabelling: an edit
made at random still teaches what it achieves). One Node process per work (render_many).
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/rec_data.py <out.jsonl> <seed_a> <seed_b> [K=24]
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_data as D  # noqa: E402
import wm2_plan as PL  # noqa: E402
import wm3_build as W  # noqa: E402

BINS = [-2, -1, 1, 2]
FRAC = {-2: 0.0, -1: 0.05, 1: 0.3, 2: 0.7}  # for parameters at 0: absolute position in the range


def edit_value(c, b):
    nid, pid, v0, lo, hi = c
    if v0 > 0:
        return float(np.clip(v0 * 2.0 ** b, lo, hi))
    return float(lo + FRAC[b] * (hi - lo))


def main(out, a, b, k=24):
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    rng = np.random.default_rng(a)
    with open(out, "a") as f:
        for seed in range(a, b):
            if seed in done:
                continue
            d = tempfile.mkdtemp(prefix="rec-")
            try:
                w, g, ctrls = PL.make_work(seed, d)
                if not ctrls:
                    continue
                pairs = [(i, bb) for i in range(len(ctrls)) for bb in BINS]
                pick = [pairs[j] for j in rng.choice(len(pairs), size=min(k, len(pairs)), replace=False)]
                ops_list = [[]] + [[{"op": "setParam", "node": ctrls[i][0], "param": ctrls[i][1], "value": round(edit_value(ctrls[i], bb), 6)}]
                                   for i, bb in pick]
                S = D.render_many(w, ops_list)
                base = S[0]
                if base is None:
                    continue
                edits = []
                for (i, bb), s in zip(pick, S[1:]):
                    if s is None:
                        continue
                    lab = {it: W.judge(s, base, it) for it in W.INTENTS}
                    edits.append({"ctrl": i, "bin": bb, "sound": s, "y": {it: [v[0], int(v[1]), int(v[2])] for it, v in lab.items()}})
                f.write(json.dumps({"seed": seed, "graph": g, "ctrls": ctrls, "base": base, "edits": edits}) + "\n")
                f.flush()
                print(seed, len(edits), sum(e["y"][it][2] for e in edits for it in W.INTENTS), flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 24)
