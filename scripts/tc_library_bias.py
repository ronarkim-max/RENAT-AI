"""TC library checks (pre-registered in the README, 'saturation, redundancy, overfitting'):
(1) functional redundancy among library patterns: each pattern's output over 2,000 random (state, input) points;
    |correlation| >= 0.98 between two patterns = functionally redundant;
(2) niche bias / diversity at equal sample size: behaviour-combination richness and entropy of accepted laws,
    rarefied to the same number of accepted laws, plain vs L0+L1, seeds 700-709, budget 8,000."""
import json
import math
import random
import sys

import numpy as np

from genesis import invent, law_task, library

D = "research/genesis/tc/library-learning-2026-12-11/"
L0 = library.mine(library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl"))
L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(D + "library-L1-layered.json"))["L1"]]
out = {}
if "redundancy" in sys.argv:
    r = random.Random(0)
    pts = [(np.array([r.uniform(-2, 2) for _ in range(3)]), r.uniform(0, 1)) for _ in range(2000)]
    l0p = [x["pattern"] for x in L0]
    pats = l0p + [x["pattern"] for x in L1]
    vals = []
    for p in pats:  # fixed instantiation per pattern (holes filled with a fixed seed), several draws averaged over
        vs = []
        for k in range(5):
            e = library.instantiate_with(p, random.Random(100 + k), 3, l0p)
            vs.append([float(invent.ev(e, s, u)) for s, u in pts])
        vals.append(np.array(vs))
    red = []
    for i in range(len(pats)):
        for j in range(i + 1, len(pats)):
            c = np.nanmean([abs(np.corrcoef(vals[i][k], vals[j][k])[0, 1]) for k in range(5)])
            if c >= 0.98:
                red.append([i, j, round(float(c), 3)])
    out["redundancy"] = {"patterns": len(pats), "redundant_pairs": red,
                         "labels": [json.dumps(library._js(p)) if hasattr(library, "_js") else str(p) for p in pats]}
if "bias" in sys.argv:
    res = {}
    for arm in ("plain", "L0+L1"):
        accs = []
        for seed in range(700, 710):
            ctx = library.use_library([], 0.0) if arm == "plain" else library.use_layered_library(L0, L1, 0.25)
            with ctx:
                acc = invent.search(8000, seed, keep_all=True)["accepted"]
            accs.append([law_task.combo_key(a["desc"]) for a in acc])
            print(arm, seed, len(acc), flush=True)
        res[arm] = accs
    N = min(len(a) for arms in res.values() for a in arms)
    summ = {}
    for arm, accs in res.items():
        rich, ent = [], []
        for keys in accs:
            rr = random.Random(1)
            sub = rr.sample(keys, N)
            cnt = {}
            for k in sub:
                cnt[k] = cnt.get(k, 0) + 1
            p = np.array(list(cnt.values()), float) / N
            rich.append(len(cnt))
            ent.append(float(-(p * np.log(p)).sum()))
        summ[arm] = {"accepted_per_seed": [len(a) for a in accs], "rarefied_n": N, "richness": rich, "entropy": [round(e, 3) for e in ent],
                     "all_combos_union": len({k for a in accs for k in a})}
    out["bias"] = summ
print(json.dumps(out, indent=1))
