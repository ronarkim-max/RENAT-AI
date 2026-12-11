"""TC library saturation: third layer L2 mined over L0+L1 (both as atoms) from an L0+L1 search (seed 301, 15k),
then take-off L0+L1 vs L0+L1+L2 (both depth-capped to the T3 grammar) on seeds argv[2], budget 15,000."""
import json
import os
import sys

from genesis import invent, library

D = "research/genesis/tc/library-learning-2026-12-11/"
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
laws = library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl")
L0 = library.mine(laws)
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(D + "library-L1-layered.json"))["L1"]]
lpath = D + "library-L2-layered.json"
if not os.path.exists(lpath):
    with library.use_layered_library(L0, L1, 0.25, depth_cap=True):
        res = invent.search(15000, 301, keep_all=True)
    acc = [a["law"] for a in res["accepted"]]
    L2 = library.mine_over(acc, L0 + L1)
    json.dump({"source": "L0+L1 (capped) search seed 301, 15000", "accepted": len(acc),
               "L2": [dict(x, pattern=json.dumps(x["pattern"])) for x in L2]}, open(lpath, "w"), indent=1)
L2 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(lpath))["L2"]]
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm in ("L0+L1", "L0+L1+L2"):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        with library.use_layered_library(L0, L1, 0.25, l2=L2 if arm.endswith("L2") else None, depth_cap=True):
            res = invent.search(15000, seed, log=lambda s: trace.append(json.loads(s)))
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"])}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
