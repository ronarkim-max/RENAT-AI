"""System-level integration check in grammar v3 (pre-registered 12-12 04:35, before running): the adopted pieces
together versus the plain generator, same oracle, same budget (15,000 evaluations incl. seeds).
  A  plain-v3
  B  system = Stitch library (mined on the T3v3 training laws, multiset corpus, p 0.25, depth-capped)
             + int8 micro-scorer prefilter (retrained on v3 candidates, keep-90 threshold) + T3v3 proposal seeds
  B-stitch, B-micro, B-seeds: B with one piece removed (ablations, descriptive)
Primary: take-off evaluations and take-off wall seconds, A vs B, paired one-sided Wilcoxon p < 0.05, final cells
not significantly fewer. Seeds argv[2]."""
import json
import os
import random
import sys
import time

from genesis import invent, law_task, library, micro

invent.GEN_OPS1[:] = invent.OPS1 + ["frac", "sign"]
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
D = "research/genesis/tc/library-learning-2026-12-11/"
spath = D + "library-stitch-v3.json"
if not os.path.exists(spath):
    from stitch_core import compress
    laws = library.laws_from_rows("research/genesis/fc/t3v3-2026-12-11/t3v3-train.jsonl")
    res = compress([library.to_stitch(e) for L in laws for e in library.law_exprs(L)], iterations=8, max_arity=3)
    json.dump({"tool": "stitch_core 0.1.29 (MIT)", "corpus": "t3v3-train (multiset)",
               "abstractions": [{"name": a.name, "arity": a.arity, "body": a.body} for a in res.abstractions]}, open(spath, "w"), indent=1)
S = json.load(open(spath))["abstractions"]
PF = micro.prefilter(D + "micro-scorer-v3.json")
ops = law_task.ops_for(3)
props = []
for line in open("research/genesis/fc/t3v3-2026-12-11/proposals-t3v3.jsonl", encoding="utf-8"):
    try:
        L = json.loads(law_task._extract(json.loads(line)["answer"]))
    except Exception:  # noqa: BLE001
        continue
    if law_task.check_grammar(L, ops) is None:
        props.append({"n": int(L["n"]), "f": [law_task._tup(f) for f in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])})
ARMS = {"A": (0, 0, 0), "B": (1, 1, 1), "B-stitch": (0, 1, 1), "B-micro": (1, 0, 1), "B-seeds": (1, 1, 0)}
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
for seed in SEEDS:
    for arm, (st, mi, se) in ARMS.items():
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace, t0 = [], time.perf_counter()
        order = None
        if se:
            order = list(props)
            random.Random(seed).shuffle(order)
        ctx = library.use_stitch_library(S, 0.25) if st else library.use_library([], 0.0)
        with ctx:
            res = invent.search(15000, seed, init=order, prefilter=PF if mi else None,
                                log=lambda s: trace.append(dict(json.loads(s), s=round(time.perf_counter() - t0, 2))))
        tk = next((x for x in trace if x["cells"] >= 12), None)
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": tk["it"] if tk else None, "takeoff_s": tk["s"] if tk else None,
                                        "cells_final": len(res["archive"]), "seconds": round(time.perf_counter() - t0, 2), "skipped": res["skipped"]}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
