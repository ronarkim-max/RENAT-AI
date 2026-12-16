"""VIS-INV-6 (PREREG-VINV6.md): zero-shot agreement gate vs actual transfer across 6 candidate correspondences."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import vmed as V, vinv as VI, inv4 as I4, vinv4 as V4, vinv5 as V5
torch.set_num_threads(1)
LORD = {"regularity": ["regular", "somewhat", "irregular"], "pace": ["slow", "moderate", "fast"], "memory": ["short", "medium", "long"], "gain": ["down", "loose", "up"], "drift": ["down", "none", "up"]}
VORD = {"regularity": ["periodic", "somewhat", "irregular"], "scale": ["coarse", "medium", "fine"], "density": ["sparse", "medium", "dense"], "edges": ["soft", "medium", "hard"]}
PAIRS = {"P1": ("regularity", 1, "regularity", 1, -1.0, False), "P2": ("pace", 0, "scale", 4, 1.0, False), "P3": ("memory", 4, "regularity", 1, 1.0, True),
         "P4": ("gain", 5, "density", 0, 1.0, False), "P5": ("drift", 8, "edges", 5, 1.0, False), "P6": ("regularity", 1, "density", 0, 1.0, False)}


def main(out):
    LP = I4.parts(); VP = VI.parts()
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]
    law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    rng0 = random.Random(79); test = []
    while len(test) < 3000 * 6:
        c = V.random_combo(VP, rng0); st, d = V.run(VP, c)
        if d is not None:
            test.append((c, V.categories(d)))
    res = {}
    for name, (lk, li, vk, vi, vs, rev) in PAIRS.items():
        rkL = V4.ranks(LP.desc[:, li]); rkV = V4.ranks(vs * VP.desc[:, vi])
        vord = VORD[vk][::-1] if rev else VORD[vk]  # P3: long memory <-> periodic (the high-autocorrelation end)
        XL = np.stack([V4.feats(rkL, r["c"]) for r in law]); YL = np.array([LORD[lk].index(r["cats"][lk]) for r in law])
        XVall = np.stack([V4.feats(rkV, r["c"]) for r in vis]); YVall = np.array([vord.index(r["cats"][vk]) for r in vis])
        g = V5.fit(XL, YL, XL[:1], YL[:1], 0.0, 0)  # law-only expert: trained on law rows only (w=0: no second set)
        sub = np.random.default_rng(5).permutation(len(vis))[:20000]
        acc0 = float(V5.acc(g, XVall[sub], YVall[sub]).mean()); maj = float(np.bincount(YVall[sub], minlength=3).max() / len(sub)); gate = acc0 - maj
        tr = []
        for op in range(6):
            keep = np.array([r["c"][4] != op for r in vis]); Xv, Yv = XVall[keep], YVall[keep]
            T = [(c, cat) for c, cat in test if c[4] == op][:3000]; XT = np.stack([V4.feats(rkV, c) for c, _ in T]); YT = np.array([vord.index(cat[vk]) for _, cat in T])
            for seed in (0, 1):
                nr = V5.fit(Xv, Yv, XL, YL, 1.0, seed); nv = V5.fit(Xv, Yv, XL, YL, 0.0, seed)
                tr.append(float(V5.acc(nr, XT, YT).mean() - V5.acc(nv, XT, YT).mean()))
        res[name] = {"pair": f"law {lk} <-> vis {vk}{' (reversed)' if rev else ''}", "zero_shot_acc": round(acc0, 4), "majority": round(maj, 4), "gate": round(gate, 4), "transfer": round(float(np.mean(tr)), 4), "transfer_cells": [round(x, 3) for x in tr]}
        print(name, res[name], flush=True)
    from scipy.stats import spearmanr
    gs = [res[k]["gate"] for k in PAIRS]; ts = [res[k]["transfer"] for k in PAIRS]
    rho = float(spearmanr(gs, ts).correlation); right = sum((g > 0.05) == (t > 0) for g, t in zip(gs, ts))
    summ = {"spearman": round(rho, 3), "sign_rule_correct": right, "pairs": res}
    json.dump(summ, open(out, "w"), indent=1); print(json.dumps({"spearman": rho, "sign_rule_correct": right}))


if __name__ == "__main__":
    main(sys.argv[1])
