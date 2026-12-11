"""TC library learning follow-up: evaluations until take-off (archive reaches 12 cells), budget 15,000, censored.
Pre-registered in research/genesis/tc/library-learning-2026-12-11/README.md (follow-up section)."""
import json
import sys

from genesis import invent, library

OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
BUDGET, P, TAKEOFF = 15000, 0.25, 12
mined = library.mine(library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl"))
import os
out = json.load(open(OUT)) if os.path.exists(OUT) else {"budget": BUDGET, "takeoff_cells": TAKEOFF, "runs": {}}
for seed in SEEDS:
    for arm, lib in (("A_plain", None), ("B_mined", mined)):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        log = lambda s: trace.append(json.loads(s))  # noqa: E731
        if lib is None:
            res = invent.search(BUDGET, seed, log=log)
        else:
            with library.use_library(lib, P):
                res = invent.search(BUDGET, seed, log=log)
        t = next((x["it"] for x in trace if x["cells"] >= TAKEOFF), None)
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": t, "cells_final": len(res["archive"]), "trace": trace}
        print(arm, seed, t, len(res["archive"]), flush=True)
        json.dump(out, open(OUT, "w"))
