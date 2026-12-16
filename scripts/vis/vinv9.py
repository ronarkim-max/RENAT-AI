"""VIS-INV-9 (PREREG-VINV9.md): law -> texture transfer per (relation, withheld op), checked against the VIS-INV-8 gate predictions."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aud")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import amed as A, inv4 as I4, vinv4 as V4, vinv5 as V5, vinv8 as V8
torch.set_num_threads(1)
PRED = {("RATE", 0): True, ("RATE", 1): True}  # every other cell: predicted not positive


def sample(AP, n, seed):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        c = A.random_combo(AP, rng); st, d = A.run(AP, c)
        if d is not None:
            rows.append((c, A.categories(d)))
    return rows


def main(out):
    LP = I4.parts(); AP = A.Parts(); law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    data = sample(AP, 100000, 92); test = sample(AP, 30000, 93); cells = []
    for rel, (lk, li, lo, ak, ai, sg, ao) in V8.REL.items():
        rkL = V4.ranks(LP.desc[:, li]); XL = np.stack([V4.feats(rkL, r["c"]) for r in law]); YL = np.array([lo.index(r["cats"][lk]) for r in law])
        rkA = V4.ranks(sg * AP.desc[:, ai]); XA = np.stack([V4.feats(rkA, c) for c, _ in data]); YA = np.array([ao.index(cat[ak]) for _, cat in data])
        for op in range(6):
            keep = np.array([c[4] != op for c, _ in data]); T = [(c, cat) for c, cat in test if c[4] == op][:3000]
            XT = np.stack([V4.feats(rkA, c) for c, _ in T]); YT = np.array([ao.index(cat[ak]) for _, cat in T]); d = []
            for seed in (0, 1):
                nr = V5.fit(XA[keep], YA[keep], XL, YL, 1.0, seed); nv = V5.fit(XA[keep], YA[keep], XL, YL, 0.0, seed)
                d.append(float(V5.acc(nr, XT, YT).mean() - V5.acc(nv, XT, YT).mean()))
            tr = float(np.mean(d)); pred = PRED.get((rel, op), False)
            cells.append({"rel": rel, "op": op, "transfer": round(tr, 4), "per_seed": [round(x, 4) for x in d], "pred_positive": pred, "right": (tr > 0) == pred}); print(cells[-1], flush=True)
    right = sum(c["right"] for c in cells); json.dump({"right": right, "cells": cells}, open(out, "w"), indent=1); print(json.dumps({"right": right}))


if __name__ == "__main__":
    main(sys.argv[1])
