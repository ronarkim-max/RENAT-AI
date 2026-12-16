"""VIS-INV-3 (PREREG-VINV3.md): shared relational expert over within-medium ranks; reranks the visual proposer."""
import json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import vmed as V, vinv as VI, vinv2 as V2, inv4 as I4

torch.set_num_threads(1)
import os
REL = os.environ.get("VINV3_REL", "REG")  # REG (VIS-INV-3) or RATE (VIS-INV-3b)
if REL == "REG":
    LKEY, VKEY, LIDX, VIDX, VSIGN = "regularity", "regularity", 1, 1, -1.0
    LAWLV = {"regular": 0, "somewhat": 1, "irregular": 2}; VISLV = {"periodic": 0, "somewhat": 1, "irregular": 2}; TARGET = "irregular"
else:  # RATE: law pace (descriptor 0: peak frequency) <-> visual scale (descriptor 4: radial spectral centroid)
    LKEY, VKEY, LIDX, VIDX, VSIGN = "pace", "scale", 0, 4, 1.0
    LAWLV = {"slow": 0, "moderate": 1, "fast": 2}; VISLV = {"coarse": 0, "medium": 1, "fine": 2}; TARGET = "fine"
TAG = "" if REL == "REG" else "b"


def ranks(x):
    o = np.argsort(np.argsort(x)); return o / (len(x) - 1)


def feats(rk, c):
    i, a, j, b, o, s = c; f = np.zeros(2 + 6 + 3, np.float32); f[0] = rk[i]; f[1] = rk[j]; f[2 + o] = 1; f[8 + s] = 1; return f


def train(arm, seed, out, steps=4000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    rkL = ranks(I4.parts().desc[:, LIDX]); rkV = ranks(VSIGN * VI.parts().desc[:, VIDX])
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]; vis = [r for r in vis if r["cats"][VKEY] != TARGET]
    XV = np.stack([feats(rkV, r["c"]) for r in vis]); YV = np.array([VISLV[r["cats"][VKEY]] for r in vis])
    X, Y = XV, YV
    if arm != "vis":
        law = [json.loads(l) for l in open("var/inv4/data.jsonl")]
        law = [r for r in law if len(r["c"]) == 6 and r["c"][0] != "m"]
        YL = np.array([LAWLV[r["cats"][LKEY]] for r in law])
        if arm == "shuf":
            rng.shuffle(YL)
        XL = np.stack([feats(rkL, r["c"]) for r in law]); X = np.concatenate([XV, XL]); Y = np.concatenate([YV, YL])
    X = torch.tensor(X); Y = torch.tensor(Y)
    net = torch.nn.Sequential(torch.nn.Linear(11, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 3))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); t0 = time.time()
    for s in range(steps):
        b = torch.randint(0, len(X), (512,)); loss = torch.nn.functional.cross_entropy(net(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "rel.pt")
    print(json.dumps({"arm": arm, "seed": seed, "rows": len(X), "s": round(time.time() - t0)}), flush=True)


def load(d):
    net = torch.nn.Sequential(torch.nn.Linear(11, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 3)); net.load_state_dict(torch.load(Path(d) / "rel.pt")); net.eval(); return net


def bench(out):
    P = VI.parts(); rkV = ranks(VSIGN * P.desc[:, VIDX]); W = [dict(zip(V.KEYS, k)) for k in json.load(open(f"var/vis/tests2{TAG}.json"))["tests"]]; rows = []
    for seed in range(3):
        prop = V2.Prop(f"var/vis/v2{TAG}-visonly-{seed}"); experts = {a: load(f"var/vis/v3{TAG}-{a}-{seed}") for a in ("real", "shuf", "vis")}
        for ti, w in enumerate(W):
            for s in range(2):
                cands = prop.propose(w, 500, random.Random(97 * ti + s)); X = torch.tensor(np.stack([feats(rkV, c) for c in cands]))
                orders = {"none": list(range(len(cands)))}
                for a, net in experts.items():
                    with torch.no_grad():
                        p = torch.softmax(net(X), -1)[:, 2].numpy()
                    rp = np.argsort(np.argsort(-p)); orders[a] = list(np.argsort(rp + np.arange(len(cands))))  # rank product (sum of ranks)
                r = {"seed": seed, "t": ti, "s": s}
                for a, od in orders.items():
                    ok = 0; hit = 0
                    for k in od[:100]:
                        st, d = V.run(P, cands[k])
                        if d is not None:
                            c = V.categories(d); hit += c[VKEY] == TARGET; ok |= int(c == w)
                    r[a] = ok; r[a + "|hit"] = hit / 100
                rows.append(r)
        print("seed", seed, {a: sum(r[a] for r in rows if r["seed"] == seed) for a in ("none", "real", "shuf", "vis")}, flush=True)
    json.dump(rows, open(out, "w"))
    from scipy.stats import binomtest
    def st(a, b):
        w_ = sum(r[a] > r[b] for r in rows); l_ = sum(r[b] > r[a] for r in rows); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
    summ = {"exact": {a: sum(r[a] for r in rows) for a in ("none", "real", "shuf", "vis")}, "hit": {a: round(float(np.mean([r[a + "|hit"] for r in rows])), 4) for a in ("none", "real", "shuf", "vis")},
            "real>shuf": st("real", "shuf"), "real>vis": st("real", "vis"), "real>none": st("real", "none")}
    print(json.dumps(summ)); json.dump(summ, open(out.replace(".json", "-summary.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "train": train(a[2], int(a[3]), a[4])
    elif a[1] == "bench": bench(a[2])
