"""VIS-INV-2 (research/genesis/vis-2026-12-16/PREREG-VINV2.md): shared relation tokens across the law and visual media."""
import hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import vmed as V
import vinv as VI
import inv4 as I4
from genesis import compose as C

LAW_MAP = {"regularity": ("REG", {"regular": 0, "somewhat": 1, "irregular": 2}), "pace": ("RATE", {"slow": 0, "moderate": 1, "fast": 2})}
VIS_MAP = {"regularity": ("REG", {"periodic": 0, "somewhat": 1, "irregular": 2}), "scale": ("RATE", {"coarse": 0, "medium": 1, "fine": 2})}
LAW_ONLY = ["memory", "gain", "step", "drift"]; VIS_ONLY = ["density", "orientation", "symmetry", "edges"]


def tok(cats, medium):
    v = np.zeros(30, np.float32)
    M, ONLY, VALS, base = (LAW_MAP, LAW_ONLY, I4.VALS, 6) if medium == "law" else (VIS_MAP, VIS_ONLY, V.VALS, 18)
    for k, (sh, mp) in M.items():
        v[(0 if sh == "REG" else 3) + mp[cats[k]]] = 1
    for j, k in enumerate(ONLY):
        v[base + 3 * j + VALS[k].index(cats[k])] = 1
    return v


def law_idx(c):
    return I4.to_idx(tuple(c))


def vis_idx(c):
    return (2 * c[0] + c[1], 2 * c[2] + c[3], 3 * c[4] + c[5])


def train(arm, seed, out, steps=3000):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1); rng = np.random.default_rng(seed)
    LP = I4.parts(); VP = VI.parts()
    DL = torch.tensor(LP.desc, dtype=torch.float32); DL = (DL - DL.mean(0)) / (DL.std(0) + 1e-6); DV = VI.desc_t(VP)
    vis = [json.loads(l) for l in open("var/vis/data.jsonl")]; import os
    wk, wv = os.environ.get("VINV_WITHHOLD", "regularity:irregular").split(":")  # VIS-INV-3b withholds scale:fine
    vis = [r for r in vis if r["cats"][wk] != wv]
    TV = torch.tensor(np.stack([tok(r["cats"], "vis") for r in vis])); IV = torch.tensor([vis_idx(r["c"]) for r in vis])
    enc = torch.nn.Linear(30, 18); netV = VI.make_net(len(VP.laws)); mods = [enc, netV]
    if arm != "visonly":
        law = [json.loads(l) for l in open("var/inv4/data.jsonl")]
        if arm == "shuf":
            regs = [r["cats"]["regularity"] for r in law]; rng.shuffle(regs)
            law = [{**r, "cats": {**r["cats"], "regularity": g}} for r, g in zip(law, regs)]
        TL = torch.tensor(np.stack([tok(r["cats"], "law") for r in law])); IL = torch.tensor([law_idx(r["c"]) for r in law])
        netL = I4.make_net(len(LP.laws)); mods.append(netL)
    params = [p for m in mods for p in m.parameters()]; opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4); F = torch.nn.functional; t0 = time.time()

    def loss(net, T, I, D, b):
        l1, l2, l3 = net(enc(T[b]), D, I[b, 0], I[b, 1])
        return (F.cross_entropy(l1, I[b, 0]) + F.cross_entropy(l2, I[b, 1]) + F.cross_entropy(l3, I[b, 2]))
    for s in range(steps):
        L = loss(netV, TV, IV, DV, torch.randint(0, len(vis), (512,)))
        if arm != "visonly":
            L = L + loss(netL, TL, IL, DL, torch.randint(0, len(law), (512,)))
        opt.zero_grad(); L.backward(); opt.step()
        if s % 500 == 0:
            print(json.dumps({'step': s, 'loss': round(float(L), 3), 's': round(time.time() - t0)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); torch.save({"enc": enc.state_dict(), "netV": netV.state_dict()}, Path(out) / "net.pt")
    print(json.dumps({"arm": arm, "seed": seed, "steps": steps, "vis_rows": len(vis), "s": round(time.time() - t0)}), flush=True)


class Prop:
    def __init__(self, d):
        import torch
        VP = VI.parts(); self.torch = torch; st = torch.load(Path(d) / "net.pt")
        self.enc = torch.nn.Linear(30, 18); self.enc.load_state_dict(st["enc"]); self.net = VI.make_net(len(VP.laws)); self.net.load_state_dict(st["netV"]); self.net.eval(); self.D = VI.desc_t(VP)

    def propose(self, want, k, rng):
        torch = self.torch; g = torch.Generator().manual_seed(rng.randrange(1 << 30)); S = 2000
        with torch.no_grad():
            t = self.enc(torch.tensor(tok(want, "vis"))[None]).expand(S, 18)
            E = self.net.parts_emb(self.D); Ch = self.net.choice_emb(E)
            p1 = torch.log_softmax(self.net.q1(t[:1]) @ Ch.T, -1)[0]; ia = torch.multinomial(p1.exp(), S, replacement=True, generator=g)
            ei = Ch[ia]; p2 = torch.log_softmax(self.net.q2(torch.cat([t, ei, E.mean(0).expand_as(ei)], 1)) @ Ch.T, -1); jb = torch.multinomial(p2.exp(), 1, generator=g)[:, 0]
            ej = Ch[jb]; p3 = torch.log_softmax(self.net.h3(torch.cat([t, ei, ej, ei * ej, E.mean(0).expand_as(ei)], 1)), -1); os_ = torch.multinomial(p3.exp(), 1, generator=g)[:, 0]
            lp = p1[ia] + p2.gather(1, jb[:, None])[:, 0] + p3.gather(1, os_[:, None])[:, 0]
        seen = {}
        for a, b, c, v in zip(ia.tolist(), jb.tolist(), os_.tolist(), lp.tolist()):
            cc = (a // 2, a % 2, b // 2, b % 2, c // 3, c % 3)
            if cc not in seen or v > seen[cc]:
                seen[cc] = v
        return [c for c, _ in sorted(seen.items(), key=lambda x: -x[1])[:k]]


def tests(out, n=100000, seed=78):
    P = VI.parts(); rng = random.Random(seed); cnt = {}
    for _ in range(n):
        st, d = V.run(P, V.random_combo(P, rng))
        if d is not None:
            c = V.categories(d)
            wk, wv = __import__("os").environ.get("VINV_WITHHOLD", "regularity:irregular").split(":")
            if c[wk] == wv:
                k = V.key(c); cnt[k] = cnt.get(k, 0) + 1
    real = sorted((k for k, v in cnt.items() if v >= 2), key=lambda k: hashlib.sha256(json.dumps(list(k)).encode()).hexdigest())
    json.dump({"tests": real[:30], "n_realisable": len(real)}, open(out, "w"), indent=1); print(len(real))


def bench(tests_p, out, dirs):
    P = VI.parts(); W = [dict(zip(V.KEYS, k)) for k in json.load(open(tests_p))["tests"]]; props = {d: Prop(d) for d in dirs}; rows = []
    for ti, w in enumerate(W):
        for s in range(2):
            r = {"t": ti, "s": s}
            for d, pr in props.items():
                cands = pr.propose(w, 100, random.Random(97 * ti + s)); hit = 0; ok = 0
                for c in cands:
                    st, dd = V.run(P, c)
                    if dd is not None:
                        cat = V.categories(dd); hit += cat["regularity"] == "irregular"
                        ok |= int(cat == w)
                r[d] = ok; r[d + "|hit"] = hit / max(1, len(cands))
            rows.append(r)
        print(ti, flush=True)
    json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "train": train(a[2], int(a[3]), a[4])
    elif a[1] == "tests": tests(a[2])
    elif a[1] == "bench": bench(a[2], a[3], a[4:])
