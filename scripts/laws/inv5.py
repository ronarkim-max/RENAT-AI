"""INV-5 (research/genesis/inv4-2026-12-16/PREREG-INV5.md): refinement conditioned on an executed near-miss.
  python scripts/laws/inv5.py train <data.jsonl> <inv4_dir> <out_dir>
  python scripts/laws/inv5.py bench <inv4_dir> <inv5_dir> <out.json>
Pairs (c1, m1) -> (c2, m2) share one parent (first or second part with its side) and differ in behaviour; the network learns
p(c2 | wish = m2, c1, m1). No new simulation for training: the INV-4 experience (replay-audited, exclusions applied)."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4  # noqa: E402
from genesis import compose as C  # noqa: E402
from genesis import law_task  # noqa: E402


def make_net(n_parts):
    import torch
    import torch.nn as nn

    class R(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.pe = nn.Embedding(n_parts, d); self.pd = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d)); self.side = nn.Embedding(2, d)
            self.os = nn.Embedding(18, d)
            self.ctx = nn.Sequential(nn.Linear(54 + 3 * d, 256), nn.GELU(), nn.Linear(256, 256))
            self.q1 = nn.Linear(256, d); self.q2 = nn.Sequential(nn.Linear(256 + d, 256), nn.GELU(), nn.Linear(256, d))
            self.h3 = nn.Sequential(nn.Linear(256 + 3 * d, 256), nn.GELU(), nn.Linear(256, 18))

        def parts_emb(self, D):
            return self.pe.weight + self.pd(D)

        def choice_emb(self, E):
            return (E[:, None, :] + self.side.weight[None]).reshape(-1, E.shape[1])

        def context(self, t, m1, c1, Ch):
            ia, jb, os_ = c1[:, 0], c1[:, 1], c1[:, 2]
            return self.ctx(torch.cat([t, m1, t - m1, Ch[ia], Ch[jb], self.os(os_)], 1))

        def forward(self, t, m1, c1, D, ia, jb):
            E = self.parts_emb(D); Ch = self.choice_emb(E); h = self.context(t, m1, c1, Ch)
            l1 = self.q1(h) @ Ch.T; ei = Ch[ia]; l2 = self.q2(torch.cat([h, ei], 1)) @ Ch.T
            ej = Ch[jb]; l3 = self.h3(torch.cat([h, ei, ej, ei * ej], 1))
            return l1, l2, l3
    return R()


def pairs(rows, n, rng):
    by = {}
    for k, r in enumerate(rows):
        i, a, j, b = r["c"][:4]; by.setdefault(("A", i, a), []).append(k); by.setdefault(("B", j, b), []).append(k)
    groups = [g for g in by.values() if len(g) > 1]; out = []
    while len(out) < n:
        g = rng.choice(groups); x, y = rng.sample(g, 2)
        if rows[x]["cats"] != rows[y]["cats"]:
            out.append((x, y))
    return out


def train(data, inv4_dir, out, n_pairs=400000, epochs=4, seed=0):
    import torch
    torch.manual_seed(seed); rng = random.Random(seed); torch.set_num_threads(2)
    rows = [json.loads(l) for l in open(data)]; P = I4.parts(); D = torch.tensor(P.desc, dtype=torch.float32); D = (D - D.mean(0)) / (D.std(0) + 1e-6)
    pr = pairs(rows, n_pairs, rng); net = make_net(len(P.laws))
    sd = torch.load(Path(inv4_dir) / "net.pt"); net.load_state_dict({k: v for k, v in sd.items() if k.startswith(("pe.", "pd.", "side."))}, strict=False)
    cv = {k: torch.tensor(I4.cat_vec(r["cats"])) for k, r in enumerate(rows)}
    idx = torch.tensor([I4.to_idx(r["c"]) for r in rows])
    X1 = torch.tensor([x for x, _ in pr]); X2 = torch.tensor([y for _, y in pr])
    Cv = torch.stack([cv[k] for k in range(len(rows))])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); F = torch.nn.functional; t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(pr)); tot = 0
        for k in range(0, len(pr), 1024):
            b = perm[k:k + 1024]; x1, x2 = X1[b], X2[b]
            l1, l2, l3 = net(Cv[x2], Cv[x1], idx[x1], D, idx[x2, 0], idx[x2, 1])
            loss = (F.cross_entropy(l1, idx[x2, 0]) + F.cross_entropy(l2, idx[x2, 1]) + F.cross_entropy(l3, idx[x2, 2]))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(b)
        print(json.dumps({"epoch": ep, "loss": round(tot / len(pr), 4), "s": round(time.time() - t0)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "net.pt")
    meta = {"pairs": len(pr), "params": sum(p.numel() for p in net.parameters()), "train_s": round(time.time() - t0), "epochs": epochs}
    Path(out, "meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))


class Refiner:
    def __init__(self, d, P):
        import torch
        self.torch = torch; self.net = make_net(len(P.laws)); self.net.load_state_dict(torch.load(Path(d) / "net.pt")); self.net.eval()
        D = torch.tensor(P.desc, dtype=torch.float32); self.D = (D - D.mean(0)) / (D.std(0) + 1e-6)

    def propose(self, want, c1, m1, k, rng, samples=600):
        torch = self.torch; g = torch.Generator().manual_seed(rng.randrange(1 << 30))
        with torch.no_grad():
            E = self.net.parts_emb(self.D); Ch = self.net.choice_emb(E)
            t = torch.tensor(I4.cat_vec(want))[None]; m = torch.tensor(I4.cat_vec(m1))[None]; c = torch.tensor([I4.to_idx(c1)])
            h = self.net.context(t, m, c, Ch).expand(samples, -1)
            p1 = torch.log_softmax(self.net.q1(h[:1]) @ Ch.T, -1)[0]; ia = torch.multinomial(p1.exp(), samples, replacement=True, generator=g)
            ei = Ch[ia]; p2 = torch.log_softmax(self.net.q2(torch.cat([h, ei], 1)) @ Ch.T, -1); jb = torch.multinomial(p2.exp(), 1, generator=g)[:, 0]
            ej = Ch[jb]; p3 = torch.log_softmax(self.net.h3(torch.cat([h, ei, ej, ei * ej], 1)), -1); os_ = torch.multinomial(p3.exp(), 1, generator=g)[:, 0]
            lp = p1[ia] + p2.gather(1, jb[:, None])[:, 0] + p3.gather(1, os_[:, None])[:, 0]
        seen = {}
        for a_, b_, c_, v in zip(ia.tolist(), jb.tolist(), os_.tolist(), lp.tolist()):
            cc = (a_ // 2, a_ % 2, b_ // 2, b_ % 2, c_ // 3, c_ % 3)
            if cc not in seen or v > seen[cc]:
                seen[cc] = v
        return [cc for cc, _ in sorted(seen.items(), key=lambda x: -x[1])][:k]


def search(prop, ref, P, want, budget, rng, shuf=False, first=30, step=10):
    tried, best, sims, rounds, improved = set(), None, 0, 0, 0; hist = []
    for c in prop.propose(want, first, rng=rng):
        st, d = C.run(P, c); sims += 1; tried.add(c)
        m = law_task.categories(d) if d is not None else None; hist.append((c, m))
        if m is not None:
            sc = C.match(want, m)
            if best is None or sc > best[0]:
                best = (sc, c, m)
            if sc == 1.0:
                return {"match": 1.0, "used": sims, "rounds": 0, "improved": 0}
    while sims < budget and best is not None:
        rounds += 1; before = best[0]; c1, m1 = best[1], best[2]
        if shuf:  # the observation of a different tried composition
            others = [h for h in hist if h[1] is not None and h[0] != c1]
            if others:
                m1 = rng.choice(others)[1]
        props = [c for c in ref.propose(want, c1, m1, 40, rng) if c not in tried][:min(step, budget - sims)]
        if not props:
            break
        for c in props:
            st, d = C.run(P, c); sims += 1; tried.add(c); m = law_task.categories(d) if d is not None else None; hist.append((c, m))
            if m is not None:
                sc = C.match(want, m)
                if sc > best[0]:
                    best = (sc, c, m)
                if sc == 1.0:
                    return {"match": 1.0, "used": sims, "rounds": rounds, "improved": improved + 1}
        improved += best[0] > before
    return {"match": best[0] if best else 0.0, "used": sims, "rounds": rounds, "improved": improved}


def bench(inv4_dir, inv5_dir, out):
    rows = json.load(open(I4.BENCH))["rows"]; targets = [r["want"] for r in rows]
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws); prop = I4.Proposer(inv4_dir, P); ref = Refiner(inv5_dir, P); res = []
    for ti, want in enumerate(targets):
        r = {"want": want}
        for name, f in (("INV4", lambda: I4.inv4_search(prop, P, want, 100, random.Random(ti))),
                        ("INV5", lambda: search(prop, ref, P, want, 100, random.Random(ti))),
                        ("INV5-shuf", lambda: search(prop, ref, P, want, 100, random.Random(ti), shuf=True))):
            t1 = time.time(); o = f(); r[name] = {k: v for k, v in o.items() if k in ("match", "used", "rounds", "improved")} | {"s": round(time.time() - t1, 3)}
        res.append(r); print(json.dumps({"t": ti, **{k: r[k]["match"] for k in r if k != "want"}}), flush=True)
    summ = {n: {"exact": sum(r[n]["match"] == 1.0 for r in res), "mean_match": round(float(np.mean([r[n]["match"] for r in res])), 3),
                "mean_s": round(float(np.mean([r[n]["s"] for r in res])), 3)} for n in ("INV4", "INV5", "INV5-shuf")}
    rr = [r["INV5"] for r in res if r["INV5"].get("rounds")]
    summ["INV5"]["refine_rounds"] = sum(x["rounds"] for x in rr); summ["INV5"]["rounds_improving"] = sum(x["improved"] for x in rr)
    json.dump({"summary": summ, "rows": res}, open(out, "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "train":
        train(a[2], a[3], a[4])
    elif a[1] == "bench":
        bench(a[2], a[3], a[4])
