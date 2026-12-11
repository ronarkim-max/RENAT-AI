"""TC: operator selection by experience. Each candidate unary operator with new semantics is added to the generator
alone (and all together); plain generator (no library) so only the operator differs. Seeds argv[2], budget 15,000."""
import json
import os
import sys

import numpy as np

from genesis import invent, law_task

OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
ARMS = {"base": [], **{f"+{o}": [o] for o in invent.OPS1_EXT}, "+all": list(invent.OPS1_EXT)}
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm, extra in ARMS.items():
        if f"{arm}/{seed}" in out["runs"]:
            continue
        invent.GEN_OPS1[:] = invent.OPS1 + extra
        trace = []
        res = invent.search(15000, seed, keep_all=True, log=lambda s: trace.append(json.loads(s)))
        acc = res["accepted"]
        nov = np.array([a["novelty"] for a in acc]) if acc else np.array([0.0])
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"]),
                                        "accepted": len(acc), "combos": sorted({law_task.combo_key(a["desc"]) for a in acc}),
                                        "novelty_q95": float(np.quantile(nov, 0.95)), "uses_new_op": sum(any(o in json.dumps(a["law"]) for o in extra) for a in acc) if extra else 0}
        r = out["runs"][f"{arm}/{seed}"]
        print(arm, seed, r["takeoff_it"], r["cells_final"], r["accepted"], len(r["combos"]), round(r["novelty_q95"], 2), r["uses_new_op"], flush=True)
        json.dump(out, open(OUT, "w"))
invent.GEN_OPS1[:] = invent.OPS1
