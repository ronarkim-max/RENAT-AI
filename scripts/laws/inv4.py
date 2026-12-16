"""INV-4 (research/genesis/inv4-2026-12-16/PREREG-INV4.md): RENAT's own network for inverse design of laws by composition.
  python scripts/laws/inv4.py data <out.jsonl> <n_compositions> <seed>     hindsight-relabelled experience (exclusions applied)
  python scripts/laws/inv4.py audit <data.jsonl> <n>                         replay audit (stage + categories must reproduce)
  python scripts/laws/inv4.py train <data.jsonl> <out_dir>
  python scripts/laws/inv4.py bench <model_dir> <out.json> [--warm 6000]     strict 30 targets, all arms
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genesis import compose as C  # noqa: E402
from genesis import invent, law_task  # noqa: E402

MEM = "research/genesis/fc/t3v3-2026-12-11/t3v3-train.jsonl"
LOCKED = "research/genesis/fc/t3v3-2026-12-11/t3v3-eval-targets.jsonl"
BENCH = "research/table/compose-2026-12-16/bench-strict-nocompose-targets.json"
HANDOFF = "research/table/compose-2026-12-16/handoff/rows.jsonl"
VALS = {"pace": ["slow", "moderate", "fast"], "regularity": ["regular", "somewhat", "irregular"], "memory": ["short", "medium", "long"],
        "gain": ["up", "down", "loose"], "step": ["up", "down", "flat"], "drift": ["up", "down", "none"]}


def key(c):
    return tuple(c[k] for k in C.KEYS)


def excluded():
    ex = {key(r["want"]) for r in json.load(open(BENCH))["rows"]}; nb = len(ex)
    for line in open(LOCKED, encoding="utf-8"):
        t = json.loads(line); c = t.get("combo")
        c = json.loads(c) if isinstance(c, str) else c
        if isinstance(c, dict):
            ex.add(key(c))
    return ex, nb


def is_excluded(cats, ex):
    return key(cats) in ex or law_task.is_eval_combo(json.dumps(cats, sort_keys=True))


def parts():
    laws, _ = C.memory_laws(MEM); return C.Parts(laws)


def make_data(out, n, seed):
    rng = random.Random(seed); P = parts(); ex, nb = excluded(); kept = drop = 0; t0 = time.time()
    with open(out, "w") as f:
        # the Table handoff rows first (compositions, train split, replay-verified there; re-checked by audit here)
        for line in open(HANDOFF):
            r = json.loads(line); g = r["generator"]
            if g.get("kind") != "compose" or r["stage"] != "accepted" or r["split"] != "train":
                continue
            c = (g["parts"][0], g["states"][0], g["parts"][1], g["states"][1], C.OUTS.index(g["out"]), g["scale"])
            if is_excluded(r["categories"], ex):
                drop += 1; continue
            f.write(json.dumps({"c": c, "cats": r["categories"], "src": "table-handoff"}) + "\n"); kept += 1
        for k in range(n):
            c = C.random_combo(P, rng); st, d = C.run(P, c)
            if d is None:
                continue
            cats = law_task.categories(d)
            if is_excluded(cats, ex):
                drop += 1; continue
            f.write(json.dumps({"c": list(c), "cats": cats, "src": "inv4-sim"}) + "\n"); kept += 1
            if k % 20000 == 0:
                print(json.dumps({"sims": k, "kept": kept, "dropped_excluded": drop, "s": round(time.time() - t0)}), flush=True)
    json.dump({"kept": kept, "dropped_excluded": drop, "excluded_combos": len(ex), "bench_combos": nb, "sims": n, "seconds": round(time.time() - t0)},
              open(out.replace(".jsonl", "-stats.json"), "w"), indent=1)


def audit(data, n):
    rows = [json.loads(l) for l in open(data)]; rng = random.Random(1); P = parts(); bad = 0
    for r in rng.sample(rows, min(n, len(rows))):
        st, d = C.run(P, tuple(r["c"]))
        if d is None or law_task.categories(d) != r["cats"]:
            bad += 1
    print(json.dumps({"audited": min(n, len(rows)), "mismatch": bad})); return bad


def cat_vec(c):
    v = np.zeros(18, np.float32)
    for j, k in enumerate(C.KEYS):
        v[3 * j + VALS[k].index(c[k])] = 1
    return v


def make_net(n_parts, dd=9):
    import torch
    import torch.nn as nn

    class G(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.pe = nn.Embedding(n_parts, d); self.pd = nn.Sequential(nn.Linear(dd, d), nn.GELU(), nn.Linear(d, d))
            self.side = nn.Embedding(2, d)
            self.q1 = nn.Sequential(nn.Linear(18, 256), nn.GELU(), nn.Linear(256, d))
            self.q2 = nn.Sequential(nn.Linear(18 + 2 * d, 256), nn.GELU(), nn.Linear(256, d))
            self.h3 = nn.Sequential(nn.Linear(18 + 4 * d, 256), nn.GELU(), nn.Linear(256, 18))

        def parts_emb(self, D):
            return self.pe.weight + self.pd(D)  # [N, d]

        def choice_emb(self, E):  # (part, side) pairs -> [2N, d]
            return (E[:, None, :] + self.side.weight[None]).reshape(-1, E.shape[1])

        def forward(self, t, D, ia, jb):
            E = self.parts_emb(D); Ch = self.choice_emb(E)
            l1 = self.q1(t) @ Ch.T
            ei = Ch[ia]; l2 = self.q2(torch.cat([t, ei, E.mean(0).expand_as(ei)], 1)) @ Ch.T
            ej = Ch[jb]; l3 = self.h3(torch.cat([t, ei, ej, ei * ej, E.mean(0).expand_as(ei)], 1))
            return l1, l2, l3
    return G()


def to_idx(c):
    i, a, j, b, o, s = c; return 2 * i + a, 2 * j + b, 3 * o + s


def train(data, out, epochs=8, seed=0):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(2)
    rows = [json.loads(l) for l in open(data)]; P = parts(); D = torch.tensor(P.desc, dtype=torch.float32)
    D = (D - D.mean(0)) / (D.std(0) + 1e-6)
    T = torch.tensor(np.stack([cat_vec(r["cats"]) for r in rows])); I = torch.tensor([to_idx(r["c"]) for r in rows])
    cnt = {}
    for r in rows:
        cnt[key(r["cats"])] = cnt.get(key(r["cats"]), 0) + 1
    w = torch.tensor([1 / math.sqrt(cnt[key(r["cats"])]) for r in rows]); w = w / w.mean()
    net = make_net(len(P.laws)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); F = torch.nn.functional; t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(rows)); tot = 0
        for k in range(0, len(rows), 512):
            b = perm[k:k + 512]; l1, l2, l3 = net(T[b], D, I[b, 0], I[b, 1])
            nll = F.cross_entropy(l1, I[b, 0], reduction="none") + F.cross_entropy(l2, I[b, 1], reduction="none") + F.cross_entropy(l3, I[b, 2], reduction="none")
            loss = (nll * w[b]).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(b)
        print(json.dumps({"epoch": ep, "loss": round(tot / len(rows), 4), "s": round(time.time() - t0)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "net.pt")
    meta = {"rows": len(rows), "combos": len(cnt), "params": sum(p.numel() for p in net.parameters()), "train_s": round(time.time() - t0), "epochs": epochs}
    Path(out, "meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))


class Proposer:
    def __init__(self, d, P):
        import torch
        self.torch = torch; self.P = P; self.net = make_net(len(P.laws)); self.net.load_state_dict(torch.load(Path(d) / "net.pt")); self.net.eval()
        D = torch.tensor(P.desc, dtype=torch.float32); self.D = (D - D.mean(0)) / (D.std(0) + 1e-6)

    def propose(self, want, k=100, samples=2000, rng=None):
        torch = self.torch; g = torch.Generator().manual_seed(rng.randrange(1 << 30) if rng else 0)
        with torch.no_grad():
            t = torch.tensor(cat_vec(want))[None].expand(samples, 18)
            E = self.net.parts_emb(self.D); Ch = self.net.choice_emb(E)
            l1 = self.net.q1(t[:1]) @ Ch.T; p1 = torch.log_softmax(l1, -1)[0]
            ia = torch.multinomial(p1.exp(), samples, replacement=True, generator=g)
            ei = Ch[ia]; l2 = self.net.q2(torch.cat([t, ei, E.mean(0).expand_as(ei)], 1)) @ Ch.T; p2 = torch.log_softmax(l2, -1)
            jb = torch.multinomial(p2.exp(), 1, generator=g)[:, 0]
            ej = Ch[jb]; l3 = self.net.h3(torch.cat([t, ei, ej, ei * ej, E.mean(0).expand_as(ei)], 1)); p3 = torch.log_softmax(l3, -1)
            os_ = torch.multinomial(p3.exp(), 1, generator=g)[:, 0]
            lp = p1[ia] + p2.gather(1, jb[:, None])[:, 0] + p3.gather(1, os_[:, None])[:, 0]
        seen = {}
        for a_, b_, c_, v in zip(ia.tolist(), jb.tolist(), os_.tolist(), lp.tolist()):
            c = (a_ // 2, a_ % 2, b_ // 2, b_ % 2, c_ // 3, c_ % 3)
            if c not in seen or v > seen[c]:
                seen[c] = v
        return [c for c, _ in sorted(seen.items(), key=lambda x: -x[1])[:k]]


def inv4_search(prop, P, want, budget, rng, cond=None):
    """propose for `cond` (the wish the network is given; default the real one), score against `want`."""
    t0 = time.time(); C_ = prop.propose(cond or want, budget, rng=rng); t_prop = time.time() - t0; best = None; sims = 0
    for c in C_:
        st, d = C.run(P, c); sims += 1
        if d is not None:
            m = C.match(want, law_task.categories(d))
            if best is None or m > best["match"]:
                best = {"match": m, "combo": c}
            if m == 1.0:
                break
    return (best or {"match": 0.0}) | {"used": sims, "propose_s": round(t_prop, 3), "distinct_parts": len({c[0] for c in C_} | {c[2] for c in C_})}


def bench(model_dir, out, warm=6000, seed=0):
    rows = json.load(open(BENCH))["rows"]; targets = [r["want"] for r in rows]
    laws, cats = C.memory_laws(MEM); P = C.Parts(laws); prop = Proposer(model_dir, P)
    rng = random.Random(seed); fwd = C.Forward(); t0 = time.time()
    for _ in range(warm):
        c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); fwd.add(C.features(P, c), d)
    fwd.fit(); warm_s = time.time() - t0; res = []
    for ti, want in enumerate(targets):
        near = sorted(range(len(cats)), key=lambda i: -C.match(want, cats[i])); seeds = [laws[i] for i in near[:8]]
        other = targets[(ti + 1) % len(targets)]; r = {"want": want}
        for name, f in (("mutation", lambda: C.mutation(seeds, want, 100, random.Random(ti))),
                        ("learned_compose", lambda: C.design(P, fwd, want, 100, random.Random(ti), mix=0.3)),
                        ("INV4", lambda: inv4_search(prop, P, want, 100, random.Random(ti))),
                        ("INV4-shuf", lambda: inv4_search(prop, P, want, 100, random.Random(ti), cond=other)),
                        ("mutation-4000", lambda: C.mutation(seeds, want, 4000, random.Random(ti)))):
            t1 = time.time(); o = f(); r[name] = {k: v for k, v in o.items() if k in ("match", "used", "propose_s", "distinct_parts")} | {"s": round(time.time() - t1, 3)}
            if name == "learned_compose":
                fwd.fit()
        res.append(r)
        print(json.dumps({"t": ti, **{k: r[k]["match"] for k in r if k != "want"}}), flush=True)
    summ = {}
    for name in ("mutation", "learned_compose", "INV4", "INV4-shuf", "mutation-4000"):
        summ[name] = {"exact": sum(r[name]["match"] == 1.0 for r in res), "mean_match": round(float(np.mean([r[name]["match"] for r in res])), 3),
                      "mean_sims": round(float(np.mean([r[name].get("used", 0) for r in res])), 1), "mean_s": round(float(np.mean([r[name]["s"] for r in res])), 3)}
    json.dump({"warmup_sims": warm, "warmup_s": round(warm_s, 1), "summary": summ, "rows": res}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "data":
        make_data(a[2], int(a[3]), int(a[4]))
    elif a[1] == "audit":
        sys.exit(1 if audit(a[2], int(a[3])) else 0)
    elif a[1] == "train":
        train(a[2], a[3])
    elif a[1] == "bench":
        bench(a[2], a[3], int(a[a.index("--warm") + 1]) if "--warm" in a else 6000)
