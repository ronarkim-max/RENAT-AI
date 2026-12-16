"""VIS-INV-1 (research/genesis/vis-2026-12-16/PREREG-VINV1.md).
  python scripts/vis/vinv.py data <out.jsonl>
  python scripts/vis/vinv.py audit <data.jsonl>
  python scripts/vis/vinv.py tests <out.json>
  python scripts/vis/vinv.py train <data.jsonl> <outdir> <seed> [n_rows init(law|scratch) steps]
  python scripts/vis/vinv.py bench <tests.json> <out.json> <model_dir>...
"""
import json, math, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aud")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laws")); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import amed as V

_P = None


def parts():
    global _P
    if _P is None:
        _P = V.Parts()
    return _P


def make_data(out, n=120000, seed=5):
    P = parts(); rng = random.Random(seed); kept = drop = 0
    with open(out, "w") as f:
        for _ in range(n):
            c = V.random_combo(P, rng); st, d = V.run(P, c)
            if d is None:
                continue
            cats = V.categories(d)
            if V.is_heldout(V.key(cats)):
                drop += 1; continue
            f.write(json.dumps({"c": list(c), "cats": cats}) + "\n"); kept += 1
    print(json.dumps({"kept": kept, "dropped_heldout": drop}))


def audit(data, n=1000):
    rows = [json.loads(l) for l in open(data)]; P = parts(); bad = 0
    for r in random.Random(3).sample(rows, n):
        st, d = V.run(P, tuple(r["c"]))
        bad += d is None or V.categories(d) != r["cats"] or V.is_heldout(V.key(r["cats"]))
    print(json.dumps({"audited": n, "mismatch": bad})); return bad


def tests(out, n=100000, seed=77):
    P = parts(); rng = random.Random(seed); cnt = {}
    for _ in range(n):
        st, d = V.run(P, V.random_combo(P, rng))
        if d is not None:
            k = V.key(V.categories(d))
            if V.is_heldout(k):
                cnt[k] = cnt.get(k, 0) + 1
    import hashlib
    real = sorted((k for k, v in cnt.items() if v >= 2), key=lambda k: hashlib.sha256(json.dumps(list(k)).encode()).hexdigest())
    json.dump({"tests": real[:40], "n_realisable_heldout": len(real)}, open(out, "w"), indent=1); print(len(real))


def make_net(n_parts):
    import inv4 as I4
    return I4.make_net(n_parts, dd=6)


def desc_t(P):
    import torch
    D = torch.tensor(P.desc, dtype=torch.float32); return (D - D.mean(0)) / (D.std(0) + 1e-6)


def train(data, out, seed, n_rows=None, init="scratch", steps=None, epochs=8):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1); P = parts(); D = desc_t(P)
    rows = [json.loads(l) for l in open(data)]
    if n_rows:
        rows = rows[:n_rows]
    T = torch.tensor(np.stack([V.cat_vec(r["cats"]) for r in rows])); c = torch.tensor([r["c"] for r in rows])
    I = torch.stack([2 * c[:, 0] + c[:, 1], 2 * c[:, 2] + c[:, 3], 3 * c[:, 4] + c[:, 5]], 1)
    cnt = {}
    for r in rows:
        cnt[V.key(r["cats"])] = cnt.get(V.key(r["cats"]), 0) + 1
    w = torch.tensor([1 / math.sqrt(cnt[V.key(r["cats"])]) for r in rows]); w = w / w.mean()
    net = make_net(len(P.laws))
    if init == "law":
        sd = torch.load("var/inv4/g/net.pt"); own = net.state_dict()
        for k, v in sd.items():
            if k.split(".")[0] in ("q1", "q2", "h3", "side") and own[k].shape == v.shape:
                own[k] = v
        net.load_state_dict(own)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); F = torch.nn.functional; t0 = time.time()
    total = steps or epochs * math.ceil(len(rows) / 512); bs = 256 if steps else 512; s = 0; g = torch.Generator().manual_seed(seed)
    while s < total:
        perm = torch.randperm(len(rows), generator=g)
        for k in range(0, len(rows), bs):
            if s >= total:
                break
            b = perm[k:k + bs]; l1, l2, l3 = net(T[b], D, I[b, 0], I[b, 1])
            nll = F.cross_entropy(l1, I[b, 0], reduction="none") + F.cross_entropy(l2, I[b, 1], reduction="none") + F.cross_entropy(l3, I[b, 2], reduction="none")
            loss = (nll * w[b]).mean(); opt.zero_grad(); loss.backward(); opt.step(); s += 1
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "net.pt")
    meta = {"rows": len(rows), "init": init, "seed": seed, "steps": s, "params": sum(p.numel() for p in net.parameters()), "train_s": round(time.time() - t0)}
    Path(out, "meta.json").write_text(json.dumps(meta)); print(json.dumps(meta))


class Proposer:
    def __init__(self, d):
        import torch
        import inv4 as I4
        P = parts(); self.torch = torch; self.net = make_net(len(P.laws)); self.net.load_state_dict(torch.load(Path(d) / "net.pt")); self.net.eval(); self.D = desc_t(P)
        self._cat = I4.cat_vec; I4.cat_vec = V.cat_vec; self.I4 = I4  # reuse INV-4 sampler with this medium's wish encoding

    def propose(self, want, k, rng):
        return self.I4.Proposer.propose(self, want, k, samples=2000, rng=rng)


def search(cands, P, want):
    for n, c in enumerate(cands, 1):
        st, d = V.run(P, tuple(c))
        if d is not None and V.categories(d) == want:
            return 1, n
    return 0, len(cands)


def seeded(P, want, budget, rng):
    m = [V.match(want, V.categories(d)) for d in P.desc]; top = sorted(range(len(m)), key=lambda i: -m[i])[:8]
    return [(rng.choice(top), rng.randrange(2), rng.choice(top), rng.randrange(2), rng.randrange(6), rng.randrange(3)) for _ in range(budget)]


def bench(tests_p, out, dirs):
    P = parts(); W = [dict(zip(V.KEYS, k)) for k in json.load(open(tests_p))["tests"]]; rows = []
    props = {d: Proposer(d) for d in dirs}
    for ti, w in enumerate(W):
        for s in range(2):
            r = {"t": ti, "s": s}
            rr = random.Random(9000 + 97 * ti + s)
            r["random"] = search([V.random_combo(P, rr) for _ in range(100)], P, w)[0]
            r["seeded"] = search(seeded(P, w, 100, random.Random(5000 + 97 * ti + s)), P, w)[0]
            for d, pr in props.items():
                r[d] = search(pr.propose(w, 100, random.Random(97 * ti + s)), P, w)[0]
                r[d + "|shuf"] = search(pr.propose(W[(ti + 7) % len(W)], 100, random.Random(97 * ti + s)), P, w)[0]
            rows.append(r)
        print(ti, flush=True)
    json.dump(rows, open(out, "w")); arms = [k for k in rows[0] if k not in ("t", "s")]
    print(json.dumps({a: sum(r[a] for r in rows) for a in arms}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "data": make_data(a[2])
    elif a[1] == "audit": sys.exit(audit(a[2]) > 0)
    elif a[1] == "tests": tests(a[2])
    elif a[1] == "train": train(a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else None, a[6] if len(a) > 6 else "scratch", int(a[7]) if len(a) > 7 else None)
    elif a[1] == "bench": bench(a[2], a[3], a[4:])
