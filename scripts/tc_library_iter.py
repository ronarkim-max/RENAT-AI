"""TC library learning, second abstraction round (pre-registered in the README, 'iteration' section).
Stage 1 (mine): search with L0 on seed 300 (budget 15k, keep_all) -> mine L1 from its accepted laws (expanded to base grammar).
Stage 2 (compare): take-off time with L0 vs L1 on seeds given in argv[2] (budget 15k)."""
import json
import os
import sys

from genesis import invent, library

D = "research/genesis/tc/library-learning-2026-12-11/"
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
BUDGET, P, TAKEOFF = 15000, 0.25, 12
L0 = library.mine(library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl"))
lpath = D + "library-L1.json"
if not os.path.exists(lpath):
    with library.use_library(L0, P):
        res = invent.search(BUDGET, 300, keep_all=True)
    laws = [{"n": a["law"]["n"], "f": a["law"]["f"], "out": a["law"]["out"], "scale": a["law"]["scale"]} for a in res["accepted"]]
    L1 = library.mine(laws)
    json.dump({"source": "L0 search seed 300, budget 15000", "accepted": len(laws),
               "L0": [json.dumps(x["pattern"]) for x in L0], "L1": [dict(x, pattern=json.dumps(x["pattern"])) for x in L1]},
              open(lpath, "w"), indent=1)
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(lpath))["L1"]]
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm, lib in (("L0", L0), ("L1", L1)):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        with library.use_library(lib, P):
            res = invent.search(BUDGET, seed, log=lambda s: trace.append(json.loads(s)))
        t = next((x["it"] for x in trace if x["cells"] >= TAKEOFF), None)
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": t, "cells_final": len(res["archive"])}
        print(arm, seed, t, len(res["archive"]), flush=True)
        json.dump(out, open(OUT, "w"))
