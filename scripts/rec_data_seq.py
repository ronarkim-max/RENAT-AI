"""REC-4 data: two-step edit chains (intermediate states) for observe->revise training.
Per work: base render; K1 first edits (states s1); for each, K2 second edits applied on top (s2). Every (s1 -> s2) step
is a training transition with the *edited* graph as the state (sequential HER: goal = achieved s2 features, context = s1).
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/rec_data_seq.py <out.jsonl> <seed_a> <seed_b> [K1=8] [K2=3]
Rows: {seed, graph, ctrls, base, first: [{ctrl, bin, value, sound, second: [{ctrl, bin, sound}]}]}"""
import copy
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
from rec_data import BINS, edit_value  # noqa: E402


def main(out, a, b, k1=8, k2=3):
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    rng = np.random.default_rng(a + 7)
    with open(out, "a") as f:
        for seed in range(a, b):
            if seed in done:
                continue
            d = tempfile.mkdtemp(prefix="recs-")
            try:
                w, g, ctrls = PL.make_work(seed, d)
                if len(ctrls) < 2:
                    continue
                firsts = [(int(rng.integers(len(ctrls))), int(rng.choice(BINS))) for _ in range(k1)]
                ops_list, meta = [[]], [None]
                for fi, (i, bb) in enumerate(firsts):
                    c = ctrls[i]; v = round(edit_value(c, bb), 6)
                    op1 = {"op": "setParam", "node": c[0], "param": c[1], "value": v}
                    ops_list.append([op1]); meta.append((fi, None))
                    c1 = [list(x) for x in ctrls]; c1[i][2] = v
                    for _ in range(k2):
                        j = int(rng.integers(len(ctrls)))
                        while j == i:
                            j = int(rng.integers(len(ctrls)))
                        b2 = int(rng.choice(BINS)); v2 = round(edit_value(tuple(c1[j]), b2), 6)
                        ops_list.append([op1, {"op": "setParam", "node": c1[j][0], "param": c1[j][1], "value": v2}]); meta.append((fi, (j, b2, v2)))
                S = D.render_many(w, ops_list)
                if S[0] is None:
                    continue
                first = [{"ctrl": i, "bin": bb, "value": ops_list[1 + fi * (k2 + 1)][0]["value"], "sound": None, "second": []} for fi, (i, bb) in enumerate(firsts)]
                for (m, s) in zip(meta[1:], S[1:]):
                    fi, sec = m
                    if sec is None:
                        first[fi]["sound"] = s
                    elif s is not None:
                        first[fi]["second"].append({"ctrl": sec[0], "bin": sec[1], "value": sec[2], "sound": s})
                first = [x for x in first if x["sound"] is not None]
                f.write(json.dumps({"seed": seed, "graph": g, "ctrls": ctrls, "base": S[0], "first": first}) + "\n"); f.flush()
                print(seed, len(first), sum(len(x["second"]) for x in first), flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__" and sys.argv[1] != "torows":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *(int(x) for x in sys.argv[4:6]))


def to_rows(seq_path, out_path):
    """Seq rows -> rec_data-style rows: one row from the base state (first edits) and one per intermediate state s1
    (graph params and ctrl values updated with the first edit; edits = the second edits). Pseudo-seeds keep works apart."""
    with open(out_path, "w") as f:
        for l in open(seq_path):
            r = json.loads(l)
            f.write(json.dumps({"seed": r["seed"], "graph": r["graph"], "ctrls": r["ctrls"], "base": r["base"],
                                "edits": [{"ctrl": x["ctrl"], "bin": x["bin"], "sound": x["sound"]} for x in r["first"]]}) + "\n")
            for k, x in enumerate(r["first"]):
                if not x["second"]:
                    continue
                g = copy.deepcopy(r["graph"]); c = [list(y) for y in r["ctrls"]]
                nid, pid = c[x["ctrl"]][0], c[x["ctrl"]][1]
                g["nodes"][nid]["params"][pid] = x["value"]; c[x["ctrl"]][2] = x["value"]
                f.write(json.dumps({"seed": r["seed"] * 100 + k + 1, "graph": g, "ctrls": c, "base": x["sound"],
                                    "edits": [{"ctrl": y["ctrl"], "bin": y["bin"], "sound": y["sound"]} for y in x["second"]]}) + "\n")


if __name__ == "__main__" and sys.argv[1] == "torows":
    to_rows(sys.argv[2], sys.argv[3])
