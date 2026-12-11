"""T3 loop, step 2 (model -> discovery): seed the invention search with the model's own proposals.
Arms (seeds argv[2], budget 15,000 including the proposal evaluations): plain, plain+T3, L0+L1, L0+L1+T3, L0+L1+base(GBNF).
Proposals: var files staged from the PC (law-sample, 400 each, training-split prompts never trained on)."""
import json
import os
import random
import sys

from genesis import invent, law_task, library

D = "research/genesis/tc/library-learning-2026-12-11/"
P = "research/genesis/fc/t3-law-2026-12-11/eval/"
OUT, SEEDS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
laws = library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl")
L0 = library.mine(laws)
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(D + "library-L1-layered.json"))["L1"]]


def proposals(path):
    out = []
    for line in open(path, encoding="utf-8"):
        a = json.loads(line)["answer"].strip().strip("`")
        a = a[4:] if a.startswith("json") else a
        i, j = a.find("{"), a.rfind("}")
        try:
            L = json.loads(a[i:j + 1])
        except Exception:  # noqa: BLE001
            continue
        if law_task.check_grammar(L) is None:
            out.append({"n": int(L["n"]), "f": [law_task._tup(f) for f in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])})
    return out


SEEDS_T3 = proposals(P + "proposals-t3.jsonl")
SEEDS_BASE = proposals(P + "proposals-base-grammar.jsonl")
out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}, "n_proposals": {"t3": len(SEEDS_T3), "base": len(SEEDS_BASE)}}
arms = {"plain": (None, None), "plain+T3": (None, SEEDS_T3), "L0+L1": ("lib", None), "L0+L1+T3": ("lib", SEEDS_T3), "L0+L1+base": ("lib", SEEDS_BASE)}
for seed in SEEDS:
    for arm, (lib, init) in arms.items():
        if f"{arm}/{seed}" in out["runs"]:
            continue
        trace = []
        ctx = library.use_layered_library(L0, L1, 0.25) if lib else library.use_library([], 0.0)
        order = list(init) if init else None
        if order:
            random.Random(seed).shuffle(order)
        with ctx:
            res = invent.search(15000, seed, keep_all=True, init=order, log=lambda s: trace.append(json.loads(s)))
        out["runs"][f"{arm}/{seed}"] = {"takeoff_it": next((x["it"] for x in trace if x["cells"] >= 12), None), "cells_final": len(res["archive"]),
                                        "combos": len({law_task.combo_key(a["desc"]) for a in res["accepted"]}), "accepted": len(res["accepted"])}
        print(arm, seed, out["runs"][f"{arm}/{seed}"], flush=True)
        json.dump(out, open(OUT, "w"))
