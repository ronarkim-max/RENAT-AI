"""VIS-INV-4 (PREREG-VINV4.md): withheld-operator transfer; direct accuracy test."""
import json, random, sys, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import vmed as V, vinv as VI, inv4 as I4
torch.set_num_threads(1)
RELS = {"REG": ("regularity", "regularity", 1, 1, -1.0, {"regular": 0, "somewhat": 1, "irregular": 2}, {"periodic": 0, "somewhat": 1, "irregular": 2}),
        "RATE": ("pace", "scale", 0, 4, 1.0, {"slow": 0, "moderate": 1, "fast": 2}, {"coarse": 0, "medium": 1, "fine": 2})}


def ranks(x):
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def feats(rk, c):
    i, a, j, b, o, s = c; f = np.zeros(11, np.float32); f[0] = rk[i]; f[1] = rk[j]; f[2 + o] = 1; f[8 + s] = 1; return f


def mk():
    return torch.nn.Sequential(torch.nn.Linear(11, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 3))


def main(out):
    LP = I4.parts(); VP = VI.parts()
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]
    law = [json.loads(l) for l in open("var/inv4/data.jsonl")]; law = [r for r in law if r["c"][0] != "m"]
    rng0 = random.Random(79); test = []
    while len(test) < 5000 * 6:
        c = V.random_combo(VP, rng0); st, d = V.run(VP, c)
        if d is not None:
            test.append((c, V.categories(d)))
    res = {}; agg = []
    for rel, (lk, vk, li, vi, vs, LL, VL) in RELS.items():
        rkL = ranks(LP.desc[:, li]); rkV = ranks(vs * VP.desc[:, vi])
        XL = np.stack([feats(rkL, r["c"]) for r in law]); YLr = np.array([LL[r["cats"][lk]] for r in law])
        for op in range(6):
            vsub = [r for r in vis if r["c"][4] != op]
            XV = np.stack([feats(rkV, r["c"]) for r in vsub]); YV = np.array([VL[r["cats"][vk]] for r in vsub])
            T = [(c, cat) for c, cat in test if c[4] == op][:5000]
            XT = torch.tensor(np.stack([feats(rkV, c) for c, _ in T])); YT = np.array([VL[cat[vk]] for _, cat in T])
            cond = {}
            for seed in range(3):
                rng = np.random.default_rng(seed); preds = {}
                for arm in ("real", "shuf", "vis"):
                    torch.manual_seed(seed)
                    if arm == "vis":
                        X, Y = XV, YV
                    else:
                        YL = YLr.copy()
                        if arm == "shuf":
                            rng.shuffle(YL)
                        X, Y = np.concatenate([XV, XL]), np.concatenate([YV, YL])
                    Xt, Yt = torch.tensor(X), torch.tensor(Y); net = mk(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
                    for s in range(4000):
                        b = torch.randint(0, len(Xt), (512,)); loss = torch.nn.functional.cross_entropy(net(Xt[b]), Yt[b]); opt.zero_grad(); loss.backward(); opt.step()
                    with torch.no_grad():
                        preds[arm] = net(XT).argmax(-1).numpy() == YT
                for i in range(len(YT)):
                    agg.append((rel, op, seed, bool(preds["real"][i]), bool(preds["shuf"][i]), bool(preds["vis"][i])))
                cond[seed] = {a: round(float(p.mean()), 4) for a, p in preds.items()}
            res[f"{rel}-op{op}"] = {"n_test": len(YT), "acc": cond, "mean": {a: round(float(np.mean([cond[s][a] for s in range(3)])), 4) for a in ("real", "shuf", "vis")}}
            print(rel, op, res[f"{rel}-op{op}"]["mean"], flush=True)
    from scipy.stats import binomtest
    w = sum(a[3] and not a[4] for a in agg); l = sum(a[4] and not a[3] for a in agg)
    wv = sum(a[3] and not a[5] for a in agg); lv = sum(a[5] and not a[3] for a in agg)
    n_ge = sum(v["mean"]["real"] >= v["mean"]["shuf"] for v in res.values())
    summ = {"real>shuf": [w, l, binomtest(w, w + l).pvalue if w + l else 1.0], "real>vis": [wv, lv, binomtest(wv, wv + lv).pvalue if wv + lv else 1.0], "conditions_real_ge_shuf": n_ge, "conditions": res}
    json.dump(summ, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != "conditions"}))


if __name__ == "__main__":
    main(sys.argv[1])
