"""LED-3 (research/genesis/law-edit-2026-12-16/PREREG-LED3.md): a learned structure -> behaviour surrogate for laws of change,
used to imagine many candidate edits and simulate only the most promising.
  python scripts/laws/led3.py data <out.npz> <n_laws> <seed>
  python scripts/laws/led3.py train <data.npz> <out_dir>
  python scripts/laws/led3.py repair <surrogate_dir> <led2_policy_dir> <out.json> <tries> <seeds>
"""
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import led as L1  # noqa: E402
import led2 as L2  # noqa: E402
from genesis import invent, law_task, repair  # noqa: E402

H = 512
CATS = list(L1.CAT)


def deps(e):
    """(reads u, set of state vars read)"""
    if e[0] == "u":
        return True, set()
    if e[0] == "var":
        return False, {e[1]}
    if e[0] == "c":
        return False, set()
    u, v = False, set()
    for x in e[1:]:
        a, b = deps(x); u |= a; v |= b
    return u, v


def ngrams(e, slot, out, parent="ROOT", depth=0):
    out.append(zlib.crc32(f"{slot}|{e[0]}|{parent}|{min(depth, 4)}".encode()) % H)
    out.append(zlib.crc32(f"{e[0]}|{parent}".encode()) % H)
    if e[0] not in ("c", "var", "u"):
        for x in e[1:]:
            ngrams(x, slot, out, e[0], depth + 1)


def sym_features(law):
    n = law["n"]; v = np.zeros(H, np.float32); idx = []
    for i in range(n):
        ngrams(L2.get_inner(law, i), f"f{i}", idx)
    ngrams(law["out"], "out", idx)
    for j in idx:
        v[j] += 1.0
    v = np.log1p(v)
    adj = np.zeros((3, 4), np.float32)  # f_i reads var_0..2, u
    for i in range(n):
        u, vs = deps(L2.get_inner(law, i)); adj[i, 3] = u
        for j in vs:
            adj[i, j] = 1
    uo, vo = deps(law["out"]); outv = np.array([float(k in vo) for k in range(3)] + [float(uo)], np.float32)
    # does u reach the output through the states (closure over the read graph)?
    reach = set(k for k in range(n) if adj[k, 3]); changed = True
    while changed:
        changed = False
        for i in range(n):
            if i not in reach and any(adj[i, j] for j in reach):
                reach.add(i); changed = True
    u_out = float(uo or any(k in reach for k in vo))
    gains = []
    for i in range(3):
        gains += [law["f"][i][1][1][1] / 3, law["f"][i][2][1][1] / 2] if i < n else [0, 0]
    sc = [float(law["scale"] == s) for s in (1.0, 3.0, 10.0, 30.0)]
    return np.concatenate([v, adj.ravel(), outv, [u_out, float(n == 3)], gains, sc]).astype(np.float32)


def labels(d):
    y = np.full(7, -1, np.int64); y[0] = int(d["accept"])
    if d["accept"]:
        c = law_task.categories(np.array(d["desc"]))
        for k, name in enumerate(CATS):
            y[1 + k] = L1.CAT[name].index(c[name])
    return y


def make_data(out, n_laws, seed, per=8):
    rng = random.Random(seed); X, Y, Hs = [], [], []
    for k in range(n_laws):
        law = invent.random_law(rng)
        while k % 2 == 0 and not invent.diagnose(law)["accept"]:  # half the bases are accepted laws, so behaviour labels are plentiful
            law = invent.random_law(rng)
        sk = L1.skeleton(law); vp = L2.valid_pairs(law)
        for j in range(per + 1):
            cand = law if j == 0 else L2.apply(law, *rng.choice(vp), rng)
            X.append(sym_features(cand)); Y.append(labels(invent.diagnose(cand))); Hs.append(sk)
        if k % 2000 == 0:
            print(json.dumps({"laws": k, "rows": len(X), "acc_rate": float(np.mean([y[0] for y in Y]))}), flush=True)
    held = np.array([int(h[:8], 16) / 2 ** 32 < 0.2 for h in Hs])
    np.savez(out, X=np.stack(X), Y=np.stack(Y), held=held)


def make_net(din):
    import torch.nn as nn

    class S(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
            self.acc = nn.Linear(256, 1); self.cat = nn.Linear(256, 18)

        def forward(self, x):
            h = self.body(x); return self.acc(h).squeeze(-1), self.cat(h).view(-1, 6, 3)
    return S()


def train(data, out, epochs=15, seed=0):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(2); z = np.load(data); X, Y, held = z["X"], z["Y"], z["held"]
    net = make_net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    Xt, Yt = torch.tensor(X[~held]), torch.tensor(Y[~held]); F = torch.nn.functional
    for ep in range(epochs):
        perm = torch.randperm(len(Xt)); tot = 0
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]; a, c = net(Xt[b]); y = Yt[b]
            loss = F.binary_cross_entropy_with_logits(a, y[:, 0].float())
            m = y[:, 0] == 1
            if m.any():
                loss = loss + F.cross_entropy(c[m].reshape(-1, 3), y[m, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(b)
        print(json.dumps({"epoch": ep, "loss": round(tot / len(Xt), 4)}), flush=True)
    from sklearn.metrics import roc_auc_score
    with torch.no_grad():
        a, c = net(torch.tensor(X[held]))
    yh = Y[held]; auc = float(roc_auc_score(yh[:, 0], a.numpy())); m = yh[:, 0] == 1
    pred = c.argmax(-1).numpy()[m]; true = yh[m, 1:]
    cat_acc = [float((pred[:, k] == true[:, k]).mean()) for k in range(6)]
    maj = [float(np.max(np.bincount(true[:, k], minlength=3)) / len(true)) for k in range(6)]
    all6 = float((pred == true).all(1).mean())
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "net.pt")
    meta = {"din": int(X.shape[1]), "n_train": int((~held).sum()), "n_held": int(held.sum()), "accept_auc": auc,
            "cat_acc": dict(zip(CATS, cat_acc)), "cat_majority": dict(zip(CATS, maj)), "all6_acc_on_accepted": all6,
            "params": sum(q.numel() for q in net.parameters())}
    Path(out, "meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))


class Surrogate:
    def __init__(self, d):
        import torch
        self.torch = torch; meta = json.loads(Path(d, "meta.json").read_text()); self.net = make_net(meta["din"])
        self.net.load_state_dict(torch.load(Path(d) / "net.pt")); self.net.eval()

    def expected(self, laws, tc):
        X = self.torch.tensor(np.stack([sym_features(L) for L in laws]))
        with self.torch.no_grad():
            a, c = self.net(X)
        pa = self.torch.sigmoid(a).numpy(); pc = self.torch.softmax(c, -1).numpy()
        want = np.array([L1.CAT[k].index(tc[k]) for k in CATS])
        match = pc[:, np.arange(6), want].mean(1)
        return pa * match


def run(law, tc, rng, tries, propose, rank, max_steps=3, pool=200):
    cur = law; d = invent.diagnose(cur); s = L2.score(d, tc); sims = 1; first = 1 if s == (6, 1.0) else None
    for _ in range(max_steps):
        if s == (6, 1.0):
            break
        cands = propose(cur, d, pool if rank else tries)
        if rank:
            sc = rank(cands); cands = [cands[i] for i in np.argsort(-sc)[:tries]]
        best = None
        for cand in cands:
            dc = invent.diagnose(cand); c = L2.score(dc, tc); sims += 1
            if first is None and c == (6, 1.0):
                first = sims
            if best is None or c > best[0]:
                best = (c, cand, dc)
        if best[0] <= s:
            break
        s, cur, d = best
    return {"stage": d["stage"], "match": s[1], "full": s == (6, 1.0), "law": repair.law_json(cur), "sims": sims, "first_full": first}


def repair_eval(sdir, pdir, out, tries, seeds):
    eps = [json.loads(l) for l in open("research/genesis/fc/traj-2026-12-11/data/experience.jsonl")]
    rows = [(e["id"], L1.law_from_json(e["steps"][0]["law"]), json.loads(e["family"])) for e in eps]
    S = Surrogate(sdir); pol = L2.Policy(pdir); res = []; t0 = time.time(); tsur = [0.0, 0]

    def proposer(tc):
        def p(L, d, k):
            vp = L2.valid_pairs(L); w = pol.weights(L1.features(L, d, tc), vp)
            return [L2.apply(L, *rng_holder[0].choices(vp, weights=w)[0], rng_holder[0]) for _ in range(k)]
        return p

    def ranker(tc):
        def r(c):
            t = time.time(); v = S.expected(c, tc); tsur[0] += time.time() - t; tsur[1] += len(c); return v
        return r
    rng_holder = [None]
    for s in range(seeds):
        for j, (eid, law, tc) in enumerate(rows):
            otc = rows[(j + 1 + s) % len(rows)][2]; r = {"id": eid, "seed": s}
            for arm in ("RAND", "LED2", "SUR", "SUR-shuf"):
                rng = random.Random(zlib.crc32(f"{eid}:{s}:edits".encode())); rng_holder[0] = rng
                if arm == "RAND":
                    r[arm] = L2.run(law, tc, rng, tries, lambda L, d: "repair")
                elif arm == "LED2":
                    r[arm] = run(law, tc, rng, tries, proposer(tc), None)
                elif arm == "SUR":
                    r[arm] = run(law, tc, rng, tries, proposer(tc), ranker(tc))
                else:
                    r[arm] = run(law, tc, rng, tries, proposer(tc), ranker(otc))
            res.append(r)
        print(json.dumps({"seed": s, "done": len(res), "sec": round(time.time() - t0)}), flush=True)
    Path(out).write_text(json.dumps({"tries": tries, "seeds": seeds, "surrogate_ms_per_candidate": 1000 * tsur[0] / max(1, tsur[1]), "items": res}))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "data":
        make_data(a[2], int(a[3]), int(a[4]))
    elif a[1] == "train":
        train(a[2], a[3])
    elif a[1] == "repair":
        repair_eval(a[2], a[3], a[4], int(a[5]), int(a[6]))
