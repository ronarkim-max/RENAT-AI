"""TC library learning, layered second round (pre-registered in the README, 'iteration v2').
Stage 1: L0 search seed 300 (15k, keep_all) -> mine_over(accepted, L0) = L1 (known patterns as atoms).
Stage 2: take-off time with L0 vs L0+L1 on seeds argv[2] (15k)."""
import json
import os
import sys

from genesis import invent, library

D = "research/genesis/tc/library-learning-2026-12-11/"
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
BUDGET, P, TAKEOFF = 15000, 0.25, 12
L0 = library.mine(library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl"))
lpath = D + "library-L1-layered.json"
if not os.path.exists(lpath):
    with library.use_library(L0, P):
        res = invent.search(BUDGET, 300, keep_all=True)
    laws = [a["law"] for a in res["accepted"]]
    L1 = library.mine_over(laws, L0)
    json.dump({"source": "L0 search seed 300, budget 15000; known L0 patterns rewritten to atoms @k", "accepted": len(laws),
               "L0": [json.dumps(x["pattern"]) for x in L0], "L1": [dict(x, pattern=json.dumps(x["pattern"])) for x in L1]},
              open(lpath, "w"), indent=1)
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(lpath))["L1"]]
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm in (os.environ.get("ARMS", "L0,L0+L1").split(",")):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        ctx = (library.use_library([], 0.0) if arm == "plain" else library.use_library(L0, P) if arm == "L0"
               else library.use_layered_library(L0, L1, P))
        with ctx:
            res = invent.search(BUDGET, seed, log=lambda s: trace.append(json.loads(s)))
        t = next((x["it"] for x in trace if x["cells"] >= TAKEOFF), None)
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": t, "cells_final": len(res["archive"])}
        print(arm, seed, t, len(res["archive"]), flush=True)
        json.dump(out, open(OUT, "w"))
