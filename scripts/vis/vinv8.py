"""VIS-INV-8 (PREREG-VINV8.md): third-medium per-operator agreement gate vs VIS-INV-4 measured transfer."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aud")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import amed as A, inv4 as I4, vinv4 as V4, vinv5 as V5
torch.set_num_threads(1)
REL = {"REG": ("regularity", 1, ["regular", "somewhat", "irregular"], "regularity", 1, -1.0, ["periodic", "somewhat", "irregular"]),
       "RATE": ("pace", 0, ["slow", "moderate", "fast"], "scale", 4, 1.0, ["coarse", "medium", "fine"])}


def main(out):
    LP = I4.parts(); AP = A.Parts(); law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    rng = random.Random(91); rows = []
    while len(rows) < 30000:
        c = A.random_combo(AP, rng); st, d = A.run(AP, c)
        if d is not None:
            rows.append((c, A.categories(d)))
    v4 = json.load(open("research/genesis/vis-2026-12-16/vinv4.json"))["conditions"]; cells = []
    for rel, (lk, li, lo, ak, ai, sg, ao) in REL.items():
        rkL = V4.ranks(LP.desc[:, li]); XL = np.stack([V4.feats(rkL, r["c"]) for r in law]); YL = np.array([lo.index(r["cats"][lk]) for r in law])
        g = V5.fit(XL, YL, XL[:1], YL[:1], 0.0, 0); rkA = V4.ranks(sg * AP.desc[:, ai])
        for op in range(6):
            R = [(c, cat) for c, cat in rows if c[4] == op]; X = np.stack([V4.feats(rkA, c) for c, _ in R]); Y = np.array([ao.index(cat[ak]) for _, cat in R])
            acc = float(V5.acc(g, X, Y).mean()); maj = float(np.bincount(Y, minlength=3).max() / len(Y))
            m = v4[f"{rel}-op{op}"]["mean"]; tr = m["real"] - m["vis"]
            cells.append({"rel": rel, "op": op, "n": len(R), "gate": round(acc - maj, 4), "transfer_vinv4": round(tr, 4)}); print(cells[-1], flush=True)
    from scipy.stats import spearmanr
    rho = float(spearmanr([c["gate"] for c in cells], [c["transfer_vinv4"] for c in cells]).correlation); right = sum((c["gate"] > 0.05) == (c["transfer_vinv4"] > 0) for c in cells)
    json.dump({"spearman": round(rho, 3), "sign_right": right, "cells": cells}, open(out, "w"), indent=1); print(json.dumps({"spearman": rho, "sign_right": right}))


if __name__ == "__main__":
    main(sys.argv[1])
