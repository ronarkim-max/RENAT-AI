"""VIS-INV-5 (PREREG-VINV5.md): learned alignment gate (law-row weight chosen on seen-operator visual validation)."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import vmed as V, vinv as VI, inv4 as I4, vinv4 as V4
torch.set_num_threads(1)


def fit(XV, YV, XL, YL, w, seed, steps=4000):
    torch.manual_seed(seed); net = V4.mk(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); F = torch.nn.functional
    XVt, YVt = torch.tensor(XV), torch.tensor(YV); XLt, YLt = torch.tensor(XL), torch.tensor(YL)
    for s in range(steps):
        b = torch.randint(0, len(XVt), (512,)); loss = F.cross_entropy(net(XVt[b]), YVt[b])
        if w > 0:
            bl = torch.randint(0, len(XLt), (512,)); loss = loss + w * F.cross_entropy(net(XLt[bl]), YLt[bl])
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net


def acc(net, X, Y):
    with torch.no_grad():
        return net(torch.tensor(X)).argmax(-1).numpy() == Y


def main(out):
    LP = I4.parts(); VP = VI.parts()
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]
    law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    rng0 = random.Random(79); test = []
    while len(test) < 5000 * 6:
        c = V.random_combo(VP, rng0); st, d = V.run(VP, c)
        if d is not None:
            test.append((c, V.categories(d)))
    res = {}; agg = {"REG": [], "RATE": []}
    for rel, (lk, vk, li, vi, vs, LL, VL) in V4.RELS.items():
        rkL = V4.ranks(LP.desc[:, li]); rkV = V4.ranks(vs * VP.desc[:, vi])
        XL = np.stack([V4.feats(rkL, r["c"]) for r in law]); YL = np.array([LL[r["cats"][lk]] for r in law])
        for op in range(6):
            vsub = [r for r in vis if r["c"][4] != op]; idx = np.random.default_rng(81).permutation(len(vsub)); nv = len(vsub) // 10
            X = np.stack([V4.feats(rkV, r["c"]) for r in vsub]); Y = np.array([VL[r["cats"][vk]] for r in vsub])
            Xva, Yva, Xtr, Ytr = X[idx[:nv]], Y[idx[:nv]], X[idx[nv:]], Y[idx[nv:]]
            T = [(c, cat) for c, cat in test if c[4] == op][:5000]; XT = np.stack([V4.feats(rkV, c) for c, _ in T]); YT = np.array([VL[cat[vk]] for _, cat in T])
            cond = {}
            for seed in range(3):
                nets = {w: fit(Xtr, Ytr, XL, YL, w, seed) for w in (0.0, 0.1, 0.3, 1.0)}
                val = {w: float(acc(n, Xva, Yva).mean()) for w, n in nets.items()}; wg = max(val, key=lambda w: (val[w], -w))
                pg, pv, pr = acc(nets[wg], XT, YT), acc(nets[0.0], XT, YT), acc(nets[1.0], XT, YT)
                cond[seed] = {"w": wg, "val": {str(k): round(v, 4) for k, v in val.items()}, "gated": round(float(pg.mean()), 4), "vis": round(float(pv.mean()), 4), "real": round(float(pr.mean()), 4)}
                agg[rel] += list(zip(pg, pv))
            m = {a: round(float(np.mean([cond[s][a] for s in range(3)])), 4) for a in ("gated", "vis", "real")}
            res[f"{rel}-op{op}"] = {"per_seed": cond, "mean": m}; print(rel, op, m, [cond[s]["w"] for s in range(3)], flush=True)
    from scipy.stats import binomtest
    def st(L):
        w_ = sum(a and not b for a, b in L); l_ = sum(b and not a for a, b in L); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
    summ = {"cond_ok": sum(v["mean"]["gated"] >= v["mean"]["vis"] - 0.01 for v in res.values()), "REG_gated>vis": st(agg["REG"]), "RATE_gated>vis": st(agg["RATE"]), "conditions": res}
    json.dump(summ, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); print(json.dumps({k: v for k, v in summ.items() if k != "conditions"}, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main(sys.argv[1])
