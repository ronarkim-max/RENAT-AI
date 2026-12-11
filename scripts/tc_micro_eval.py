"""Micro-scorer in the loop: plain search vs plain + int8 scorer pre-filter (threshold keeping 90% of accepted test
candidates), same code path (micro.search_with_scorer), seeds argv[2], 15,000 oracle evaluations."""
import json
import os
import sys

from genesis import micro

OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
M = json.load(open("research/genesis/tc/library-learning-2026-12-11/micro-scorer.json"))
sc, th = micro.Int8MLP(M["q"]), M["report"]["thr_keep90"]["threshold"]
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm, s in (("plain", None), ("plain+micro", sc)):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        r = micro.search_with_scorer(15000, seed, s, th)
        t = next((x for x in r["trace"] if x["cells"] >= 12), None)
        out["runs"][f"{arm}/{seed}"] = {"takeoff_evals": t["it"] if t else None, "takeoff_s": t["s"] if t else None,
                                        "cells_final": r["cells"], "seconds": r["seconds"], "skipped": r["skipped"]}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
