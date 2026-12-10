"""TC-01 library learning experiment (pre-registered in research/genesis/tc/library-learning-2026-12-11/README.md)."""
import json
import random
import sys
import time

from genesis import invent, law_task, library

OUT = sys.argv[1]
BUDGET, P = 5000, 0.25
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [101, 102, 103, 104, 105]

laws = library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl")
mined = library.mine(laws)
r = random.Random(2026)
rand_lib, sizes = [], [x["size"] for x in mined]
while len(rand_lib) < len(mined):
    p = library.abstract(invent.rand_expr(r, 3, 3))
    if library.psize(p) == sizes[len(rand_lib)] and p not in [x["pattern"] for x in rand_lib]:
        rand_lib.append({"pattern": p, "size": library.psize(p)})


def run(seed, lib):
    t = time.time()
    if lib is None:
        res = invent.search(BUDGET, seed, keep_all=True)
    else:
        with library.use_library(lib, P):
            res = invent.search(BUDGET, seed, keep_all=True)
    acc = res["accepted"]
    arch = res["archive"].values()
    return {"cells": len(res["archive"]), "combos": len({law_task.combo_key(a["desc"]) for a in acc}),
            "pass_rate": len(acc) / BUDGET, "novelty_archive_mean": sum(a["novelty"] for a in arch) / max(1, len(arch)),
            "seconds": round(time.time() - t, 1)}


out = {"budget": BUDGET, "p": P, "mined": [dict(x, pattern=json.dumps(x["pattern"])) for x in mined],
       "random": [dict(x, pattern=json.dumps(x["pattern"])) for x in rand_lib], "runs": {}}
for seed in SEEDS:
    for arm, lib in (("A_plain", None), ("B_mined", mined), ("C_random", rand_lib)):
        out["runs"][f"{arm}/{seed}"] = run(seed, lib)
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
