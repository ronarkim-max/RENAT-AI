"""Absorb vs own: Stitch (external, MIT) abstractions vs the home-made L0 miner on the same corpus (T3 train laws,
leaf-coarsened, multiplicity kept), both depth-capped, take-off on seeds argv[2], budget 15,000."""
import json
import os
import sys

from genesis import invent, library

OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
laws = library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl")
L0 = library.mine(laws)
spath = "research/genesis/tc/library-learning-2026-12-11/library-stitch.json"
if not os.path.exists(spath):
    from stitch_core import compress
    res = compress([library.to_stitch(e) for L in laws for e in library.law_exprs(L)], iterations=8, max_arity=3)
    json.dump({"tool": "stitch_core 0.1.29 (MIT)", "abstractions": [{"name": a.name, "arity": a.arity, "body": a.body} for a in res.abstractions]},
              open(spath, "w"), indent=1)
S = json.load(open(spath))["abstractions"]
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm in ("own-L0", "stitch"):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        ctx = library.use_layered_library(L0, [], 0.25, depth_cap=True) if arm == "own-L0" else library.use_stitch_library(S, 0.25)
        with ctx:
            res = invent.search(15000, seed, log=lambda s: trace.append(json.loads(s)))
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"])}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
