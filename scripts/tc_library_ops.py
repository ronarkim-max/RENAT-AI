"""TC grammar expansion: higher-order operators with expression holes (anti-unification) on top of L0+L1.
Pre-registered in the README ('operators'). Arms: L0+L1 vs L0+L1+E, seeds argv[2], budget 15,000, keep_all.
Reports take-off (12 cells), final cells, behaviour combos, novelty quantiles, and combos per arm."""
import json
import os
import sys

import numpy as np

from genesis import invent, law_task, library

D = "research/genesis/tc/library-learning-2026-12-11/"
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
laws = library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl")
L0 = library.mine(laws)
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(D + "library-L1-layered.json"))["L1"]]
E = library.mine_operators(laws)
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm in ("L0+L1", "L0+L1+E"):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        ctx = library.use_layered_library(L0, L1, 0.25) if arm == "L0+L1" else library.use_operator_library(L0, L1, E, 0.25)
        with ctx:
            res = invent.search(15000, seed, keep_all=True, log=lambda s: trace.append(json.loads(s)))
        acc = res["accepted"]
        nov = np.array([a["novelty"] for a in acc]) if acc else np.array([0.0])
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"]),
                                        "accepted": len(acc), "combos": sorted({law_task.combo_key(a["desc"]) for a in acc}),
                                        "novelty_q50_q95_max": [float(np.quantile(nov, 0.5)), float(np.quantile(nov, 0.95)), float(nov.max())]}
        r = out["runs"][f"{arm}/{seed}"]
        print(arm, seed, r["takeoff_it"], r["cells_final"], r["accepted"], len(r["combos"]), [round(x, 2) for x in r["novelty_q50_q95_max"]], flush=True)
        json.dump(out, open(OUT, "w"))
