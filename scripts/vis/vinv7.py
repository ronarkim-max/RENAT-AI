"""VIS-INV-7 (PREREG-VINV7.md): correspondence discovery by zero-shot agreement, then transfer for the top 3."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import vmed as V, vinv as VI, inv4 as I4, vinv4 as V4, vinv5 as V5
torch.set_num_threads(1)
LAW = {"pace": (0, ["slow", "moderate", "fast"]), "regularity": (1, ["regular", "somewhat", "irregular"]), "memory": (4, ["short", "medium", "long"]),
       "gain": (5, ["down", "loose", "up"]), "step": (6, ["down", "flat", "up"]), "drift": (8, ["down", "none", "up"])}
VIS = {"density": (0, ["sparse", "medium", "dense"]), "regularity": (1, ["periodic", "somewhat", "irregular"]), "orientation": (2, ["horizontal", "isotropic", "vertical"]),
       "symmetry": (3, ["none", "one", "both"]), "scale": (4, ["coarse", "medium", "fine"]), "edges": (5, ["soft", "medium", "hard"])}
# visual descriptor direction that matches each key's natural order (regularity: autocorrelation is high for periodic)
VSIGN = {"density": 1.0, "regularity": -1.0, "orientation": 1.0, "symmetry": 1.0, "scale": 1.0, "edges": 1.0}


def main(out):
    LP = I4.parts(); VP = VI.parts()
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]; law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    sub = np.random.default_rng(5).permutation(len(vis))[:20000]; table = []
    for lk, (li, lo) in LAW.items():
        rkL = V4.ranks(LP.desc[:, li]); XL = np.stack([V4.feats(rkL, r["c"]) for r in law]); YL = np.array([lo.index(r["cats"][lk]) for r in law])
        g = V5.fit(XL, YL, XL[:1], YL[:1], 0.0, 0)
        for vk, (vi, vo) in VIS.items():
            for d in (1, -1):  # d=-1: reversed correspondence (high law level <-> low visual level)
                rkV = V4.ranks(d * VSIGN[vk] * VP.desc[:, vi]); order = vo if d == 1 else vo[::-1]
                X = np.stack([V4.feats(rkV, vis[i]["c"]) for i in sub]); Y = np.array([order.index(vis[i]["cats"][vk]) for i in sub])
                a = float(V5.acc(g, X, Y).mean()); maj = float(np.bincount(Y, minlength=3).max() / len(Y))
                table.append({"law": lk, "vis": vk, "dir": d, "gate": round(a - maj, 4), "acc": round(a, 4), "maj": round(maj, 4)})
        print(lk, "done", flush=True)
    table.sort(key=lambda r: -r["gate"]); p1 = next(i for i, r in enumerate(table) if r["law"] == "regularity" and r["vis"] == "regularity" and r["dir"] == 1)
    top = [r for r in table if not (r["law"] == "regularity" and r["vis"] == "regularity" and r["dir"] == 1)][:3]
    rng0 = random.Random(79); test = []
    while len(test) < 3000 * 6:
        c = V.random_combo(VP, rng0); st, dd = V.run(VP, c)
        if dd is not None:
            test.append((c, V.categories(dd)))
    for r in top:
        li, lo = LAW[r["law"]]; vi, vo = VIS[r["vis"]]; order = vo if r["dir"] == 1 else vo[::-1]
        rkL = V4.ranks(LP.desc[:, li]); rkV = V4.ranks(r["dir"] * VSIGN[r["vis"]] * VP.desc[:, vi])
        XL = np.stack([V4.feats(rkL, x["c"]) for x in law]); YL = np.array([lo.index(x["cats"][r["law"]]) for x in law])
        XVa = np.stack([V4.feats(rkV, x["c"]) for x in vis]); YVa = np.array([order.index(x["cats"][r["vis"]]) for x in vis]); cells = []
        for op in range(6):
            keep = np.array([x["c"][4] != op for x in vis]); T = [(c, cat) for c, cat in test if c[4] == op][:3000]
            XT = np.stack([V4.feats(rkV, c) for c, _ in T]); YT = np.array([order.index(cat[r["vis"]]) for _, cat in T])
            for seed in (0, 1):
                nr = V5.fit(XVa[keep], YVa[keep], XL, YL, 1.0, seed); nv = V5.fit(XVa[keep], YVa[keep], XL, YL, 0.0, seed)
                cells.append(float(V5.acc(nr, XT, YT).mean() - V5.acc(nv, XT, YT).mean()))
        r["transfer"] = round(float(np.mean(cells)), 4); r["cells"] = [round(x, 3) for x in cells]; print(r, flush=True)
    ok = any(r["gate"] > 0.05 and r["transfer"] > 0.05 for r in top)
    json.dump({"p1_rank": p1 + 1, "top3": top, "primary_met": ok, "table": table}, open(out, "w"), indent=1)
    print(json.dumps({"p1_rank": p1 + 1, "primary_met": ok, "top10": table[:10]}))


if __name__ == "__main__":
    main(sys.argv[1])
