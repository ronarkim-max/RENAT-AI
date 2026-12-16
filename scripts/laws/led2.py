"""LED-2 (research/genesis/law-edit-2026-12-16/PREREG-LED2.md): structural edit operators + a policy learned from hindsight
experience: P(an edit improves (oracle stage, category match) | observation, operator, slot).
  python scripts/laws/led2.py data <out.npz> <n_laws> <seed>
  python scripts/laws/led2.py train <data.npz> <out_dir>
  python scripts/laws/led2.py repair <policy_dir> <out.json> <tries> <seeds>     arms RAND / OPS-uniform / LED2 / LED2-shuf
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
from genesis import invent, law_task, repair  # noqa: E402

OPS = ["ins_u", "couple", "neg", "state_out", "resub", "gains", "scale"]
SLOTS = ["f0", "f1", "f2", "out", "-"]
PAIRS = [(o, s) for o in OPS for s in SLOTS if (o in ("gains",) and s in ("f0", "f1", "f2")) or (o == "scale" and s == "-")
         or (o == "state_out" and s == "out") or (o == "couple" and s in ("f0", "f1", "f2"))
         or (o in ("ins_u", "neg", "resub") and s in ("f0", "f1", "f2", "out"))]


def paths(e, p=()):
    yield p, e
    if e[0] not in ("c", "var", "u"):
        for i, x in enumerate(e[1:], 1):
            yield from paths(x, p + (i,))


def leaves(e):
    return [(p, x) for p, x in paths(e) if x[0] in ("c", "var", "u")]


def get_inner(law, i):
    return law["f"][i][1][2][1]


def set_inner(law, i, inner):
    f = law["f"][i]; L = dict(law, f=list(law["f"])); L["f"][i] = ("sub", ("mul", f[1][1], ("tanh", inner)), f[2]); return L


def valid_pairs(law):
    n = law["n"]; return [(o, s) for o, s in PAIRS if not (s in ("f0", "f1", "f2") and int(s[1]) >= n)]


def apply(law, op, slot, rng):
    n = law["n"]; L = {"n": n, "f": list(law["f"]), "out": law["out"], "scale": law["scale"]}
    if op == "scale":
        L["scale"] = rng.choice([1.0, 3.0, 10.0, 30.0]); return L
    if op == "gains":
        i = int(slot[1]); A, c, inner = L["f"][i][1][1][1], L["f"][i][2][1][1], get_inner(L, i)
        if rng.random() < 0.5:
            A = round(min(3.0, max(0.5, A * rng.choice([0.5, 0.7, 1.4, 2.0]))), 2)
        else:
            c = round(min(2.0, max(0.2, c * rng.choice([0.5, 0.7, 1.4, 2.0]))), 2)
        L["f"][i] = ("sub", ("mul", ("c", A), ("tanh", inner)), ("mul", ("c", c), ("var", i))); return L
    if op == "state_out":
        k = rng.randrange(n)
        L["out"] = ("var", k) if rng.random() < 0.5 else (rng.choice(invent.OPS2), ("var", k), ("var", rng.randrange(n))); return L
    e = L["out"] if slot == "out" else get_inner(L, int(slot[1]))
    if op == "resub":
        p, _ = rng.choice(list(paths(e))); ne = repair._replace(e, p, invent.rand_expr(rng, n, rng.choice([0, 1, 2])))
    elif op == "neg":
        p, sub = rng.choice(list(paths(e))); ne = repair._replace(e, p, ("neg", sub))
    elif op == "ins_u":
        p, lf = rng.choice(leaves(e)); ne = repair._replace(e, p, ("u",) if rng.random() < 0.5 else (rng.choice(invent.OPS2), lf, ("u",)))
    elif op == "couple":
        i = int(slot[1]); j = rng.choice([x for x in range(n) if x != i]); p, lf = rng.choice(leaves(e))
        ne = repair._replace(e, p, ("var", j) if rng.random() < 0.5 else (rng.choice(invent.OPS2), lf, ("var", j)))
    if slot == "out":
        L["out"] = ne; return L
    return set_inner(L, int(slot[1]), ne)


def score(d, tc):
    if not d["accept"]:
        return (repair.RANK[d["stage"]], 0.0)
    got = law_task.categories(np.array(d["desc"])); return (repair.RANK["accepted"], sum(tc[k] == got[k] for k in got) / 6)


def pair_vec(op, slot):
    v = np.zeros(len(OPS) + len(SLOTS), np.float32); v[OPS.index(op)] = 1; v[len(OPS) + SLOTS.index(slot)] = 1; return v


def make_data(out, n_laws, seed, per=24):
    rng = random.Random(seed); X, Y, H = [], [], []
    families = []
    while len(families) < 300:  # target families come from accepted laws (what a target can be)
        P = invent.random_law(rng); d = invent.diagnose(P)
        if d["accept"]:
            families.append(law_task.categories(np.array(d["desc"])))
    for k in range(n_laws):
        law = invent.random_law(rng); d = invent.diagnose(law); tc = rng.choice(families)
        if d["accept"] and score(d, tc)[1] == 1.0:
            continue
        s0 = score(d, tc); obs = L1.features(law, d, tc); sk = L1.skeleton(law); vp = valid_pairs(law)
        for _ in range(per):
            op, slot = rng.choice(vp); cand = apply(law, op, slot, rng); s1 = score(invent.diagnose(cand), tc)
            X.append(np.concatenate([obs, pair_vec(op, slot)])); Y.append(float(s1 > s0)); H.append(sk)
        if k % 500 == 0:
            print(json.dumps({"laws": k, "rows": len(X), "pos": float(np.mean(Y)) if Y else 0}), flush=True)
    held = np.array([int(h[:8], 16) / 2 ** 32 < 0.2 for h in H])
    np.savez(out, X=np.stack(X), Y=np.array(Y, np.float32), held=held)


def make_net(din):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(din, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1))


def train(data, out, epochs=20, seed=0):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1); z = np.load(data); X, Y, held = z["X"], z["Y"], z["held"]
    net = make_net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    Xt, Yt = torch.tensor(X[~held]), torch.tensor(Y[~held])
    for ep in range(epochs):
        perm = torch.randperm(len(Xt)); tot = 0
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]; loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(-1), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(b)
        if ep % 5 == 4:
            print(json.dumps({"epoch": ep, "loss": round(tot / len(Xt), 4)}), flush=True)
    from sklearn.metrics import roc_auc_score
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor(X[held])).squeeze(-1)).numpy()
    auc = float(roc_auc_score(Y[held], p)) if len(set(Y[held])) > 1 else None
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), Path(out) / "net.pt")
    meta = {"din": int(X.shape[1]), "n_train": int((~held).sum()), "n_held": int(held.sum()), "pos_rate": float(Y.mean()), "held_auc": auc,
            "params": sum(q.numel() for q in net.parameters())}
    Path(out, "meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))


class Policy:
    def __init__(self, d):
        import torch
        self.torch = torch; meta = json.loads(Path(d, "meta.json").read_text())
        self.net = make_net(meta["din"]); self.net.load_state_dict(torch.load(Path(d) / "net.pt")); self.net.eval()

    def weights(self, obs, vp):
        X = np.stack([np.concatenate([obs, pair_vec(o, s)]) for o, s in vp])
        with self.torch.no_grad():
            return self.torch.sigmoid(self.net(self.torch.tensor(X)).squeeze(-1)).numpy() + 1e-4


def run(law, tc, rng, tries, chooser, max_steps=3):
    """chooser(law, d) -> (pairs, weights) or 'repair' for repair.py's own edit distribution."""
    cur = law; d = invent.diagnose(cur); s = score(d, tc); sims = 1; first = 1 if s == (6, 1.0) else None; used = []
    for _ in range(max_steps):
        if s == (6, 1.0):
            break
        ch = chooser(cur, d); best = None
        for _ in range(tries):
            if ch == "repair":
                cand, kind = repair._edit(cur, rng)
            else:
                vp, w = ch; op, slot = rng.choices(vp, weights=w)[0]; cand = apply(cur, op, slot, rng); kind = f"{op}:{slot}"
            dc = invent.diagnose(cand); sc = score(dc, tc); sims += 1
            if first is None and sc == (6, 1.0):
                first = sims
            if best is None or sc > best[0]:
                best = (sc, cand, dc, kind)
        if best[0] <= s:
            break
        s, cur, d, k = best; used.append(k)
    return {"stage": d["stage"], "match": s[1], "full": s == (6, 1.0), "law": repair.law_json(cur), "sims": sims, "first_full": first, "edits": used}


def repair_eval(policy_dir, out, tries, seeds):
    eps = [json.loads(l) for l in open("research/genesis/fc/traj-2026-12-11/data/experience.jsonl")]
    rows = [(e["id"], L1.law_from_json(e["steps"][0]["law"]), json.loads(e["family"])) for e in eps]
    pol = Policy(policy_dir); res = []; t0 = time.time()
    for s in range(seeds):
        for j, (eid, law, tc) in enumerate(rows):
            ol, otc = rows[(j + 1 + s) % len(rows)][1:]; od = invent.diagnose(ol); r = {"id": eid, "seed": s, "stage0": invent.diagnose(law)["stage"]}
            for arm in ("RAND", "OPS-uniform", "LED2", "LED2-shuf"):
                rng = random.Random(zlib.crc32(f"{eid}:{s}:edits".encode()))
                if arm == "RAND":
                    ch = lambda L, d: "repair"  # noqa: E731
                elif arm == "OPS-uniform":
                    ch = lambda L, d: (valid_pairs(L), [1.0] * len(valid_pairs(L)))  # noqa: E731
                elif arm == "LED2":
                    ch = (lambda tc_: (lambda L, d: (valid_pairs(L), pol.weights(L1.features(L, d, tc_), valid_pairs(L)))))(tc)
                else:
                    ch = lambda L, d: (valid_pairs(L), pol.weights(L1.features(ol, od, otc), valid_pairs(L)))  # noqa: E731
                r[arm] = run(law, tc, rng, tries, ch)
            res.append(r)
        print(json.dumps({"seed": s, "done": len(res), "sec": round(time.time() - t0)}), flush=True)
    Path(out).write_text(json.dumps({"tries": tries, "seeds": seeds, "items": res}))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "data":
        make_data(a[2], int(a[3]), int(a[4]))
    elif a[1] == "train":
        train(a[2], a[3])
    elif a[1] == "repair":
        repair_eval(a[2], a[3], int(a[4]), int(a[5]))
