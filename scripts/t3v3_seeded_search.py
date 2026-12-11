"""T3v3 loop, model -> discovery, in grammar v3: does seeding the v3 search with T3v3's own proposals (400, T=0.8,
training-split prompts never trained on; 302 grammatical) speed take-off? Arms: plain-v3, plain-v3+T3v3.
Pre-registered (12-12 03:50, before running): seeds 1400-1419, budget 15,000 incl. proposal evaluations; adopt if
take-off evaluations are lower (paired one-sided Wilcoxon p < 0.05) without fewer final cells."""
import json
import os
import random
import sys

from genesis import invent, law_task

invent.GEN_OPS1[:] = invent.OPS1 + ["frac", "sign"]
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
ops = law_task.ops_for(3)
props = []
for line in open("research/genesis/fc/t3v3-2026-12-11/proposals-t3v3.jsonl", encoding="utf-8"):
    try:
        L = json.loads(law_task._extract(json.loads(line)["answer"]))
    except Exception:  # noqa: BLE001
        continue
    if law_task.check_grammar(L, ops) is None:
        props.append({"n": int(L["n"]), "f": [law_task._tup(f) for f in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])})
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}, "n_proposals": len(props)}
for seed in SEEDS:
    for arm in ("plain-v3", "plain-v3+T3v3"):
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        order = None
        if arm.endswith("T3v3"):
            order = list(props)
            random.Random(seed).shuffle(order)
        res = invent.search(15000, seed, keep_all=True, init=order, log=lambda s: trace.append(json.loads(s)))
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"]),
                                        "combos": len({law_task.combo_key(a["desc"]) for a in res["accepted"]}), "accepted": len(res["accepted"])}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
