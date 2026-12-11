"""Train the law-candidate micro-scorer (Hullyeah recipe adapted; see genesis/micro.py). Data: candidates exactly as
the search generates them (random + mutations of the growing archive), labelled by the exact oracle.
Train seeds 10000-10099, held-out seeds 0-29 (disjoint). Writes the int8 export and a report."""
import json
import random
import sys
import time

import numpy as np
import torch

from genesis import invent, micro

OUT = sys.argv[1]
if len(sys.argv) > 2 and sys.argv[2] == "--v3":  # grammar v3 generator (frac, sign): the space T3v3 works in
    invent.GEN_OPS1[:] = invent.OPS1 + ["frac", "sign"]


def collect(seeds, per_seed=1000):
    X, y = [], []
    for s in seeds:
        rng = random.Random(s)
        archive = []
        for _ in range(per_seed):
            law = invent.random_law(rng) if len(archive) < 8 or rng.random() < 0.3 else invent.mutate(rng.choice(archive), rng)
            ok = invent.evaluate(law) is not None
            if ok:
                archive.append(law)
            X.append(micro.features(law))
            y.append(1.0 if ok else 0.0)
    return np.array(X, np.float32), np.array(y, np.float32)


t = time.time()
Xtr, ytr = collect(range(10000, 10100))
Xte, yte = collect(range(0, 30))
print("data", Xtr.shape, ytr.mean(), Xte.shape, yte.mean(), round(time.time() - t, 1), flush=True)
torch.manual_seed(42)
net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
pos_w = torch.tensor((1 - ytr.mean()) / max(1e-6, ytr.mean()))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 300)
for ep in range(300):
    opt.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt).squeeze(1), yt, pos_weight=pos_w)
    loss.backward()
    opt.step()
    sched.step()
W = [m for m in net if isinstance(m, torch.nn.Linear)]
q = {}
for i, m in enumerate(W, 1):
    w = m.weight.detach().numpy()
    s = float(np.abs(w).max() / 127)
    q[f"W{i}"] = np.clip(np.round(w / s), -127, 127).astype(np.int8).ravel().tolist()
    q[f"S{i}"] = s
q["B1"], q["B2"] = W[0].bias.detach().numpy().tolist(), W[1].bias.detach().numpy().tolist()
q["B3"] = float(W[2].bias.detach().numpy()[0])
m8 = micro.Int8MLP(q)


def auc(scores, labels):
    o = np.argsort(scores)
    r = np.empty(len(scores))
    r[o] = np.arange(1, len(scores) + 1)
    p = labels == 1
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))


with torch.no_grad():
    fte = net(torch.tensor(Xte)).squeeze(1).numpy()
t = time.time()
ste = np.array([m8.score(x) for x in Xte])
us = (time.time() - t) / len(Xte) * 1e6
rep = {"recipe": "Hullyeah train_hull_policy.py adapted (16-32-16-1, int8 per-tensor sym weights, act 1/32, BCE instead of MSE+ListNet)",
       "train": {"seeds": "10000-10099", "n": int(len(ytr)), "pos_rate": float(ytr.mean())},
       "test": {"seeds": "0-29", "n": int(len(yte)), "pos_rate": float(yte.mean())},
       "auc_float": auc(fte, yte), "auc_int8": auc(ste, yte), "int8_bytes": m8.nbytes(), "int8_score_us_python": round(us, 1)}
for keep in (0.9, 0.95, 0.99):  # threshold keeping this share of accepted test candidates
    th = float(np.quantile(ste[yte == 1], 1 - keep))
    rep[f"thr_keep{int(keep * 100)}"] = {"threshold": th, "pass_rate_all": float((ste >= th).mean()), "precision": float(yte[ste >= th].mean())}
json.dump({"q": q, "report": rep}, open(OUT, "w"), indent=1)
print(json.dumps(rep, indent=1))
