"""SENS-2: learned perceptual encoder on CLAP (512) + explicit channels (22), per PREREG-SENS2 (+ addendum).
  python3 scripts/sens2_train.py <clap.json> <feats-train.json> <feats-test.json> <out_dir>
Training unit = a 5 s half (A/B). Positive pair = A and B of the same work and same intervention (InfoNCE).
Measurement = SENS-1 criterion on whole-clip vectors of the held-out test works with 6 never-trained interventions:
frac(intervention) = median_w d(base_w, var_w) / median_{w != w'} d(base_w, base_w'); >= 0.10 = sensitive.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
clap_p, ftr_p, fte_p, out = sys.argv[1:5]
C = json.load(open(clap_p))["audio"]
C = {Path(k).stem.split("__", 1)[1]: np.array(v, dtype=np.float32) for k, v in C.items()}  # drop the "train__"/"test__" prefix
FTR, FTE = json.load(open(ftr_p)), json.load(open(fte_p))
NAMES = sorted(next(iter(FTR.values()))["whole"])


def fvec(d):
    return np.array([d[n] for n in NAMES], dtype=np.float64)


# explicit normalisation from training halves only
Xtr = np.array([fvec(r[h]) for r in FTR.values() for h in ("A", "B")])
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9


def ex(d):
    return ((fvec(d) - mu) / sd).astype(np.float32)


def cl(stem):
    v = C[stem]; return v / (np.linalg.norm(v) + 1e-9)


def inp(stem, half, F):
    key = stem if half == "whole" else f"{stem}__{half}"
    return np.concatenate([cl(key), ex(F[stem][half])])


train_stems = [s for s in FTR if s in C and f"{s}__A" in C and f"{s}__B" in C]
A = torch.tensor(np.array([inp(s, "A", FTR) for s in train_stems]))
B = torch.tensor(np.array([inp(s, "B", FTR) for s in train_stems]))
D_IN = A.shape[1]


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(D_IN, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, x):
        return nn.functional.normalize(self.f(x), dim=-1)


net = Enc(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); tau = 0.1
n = len(train_stems); log = []
for ep in range(300):
    perm = torch.randperm(n); tot = 0.0
    for i in range(0, n, 256):
        idx = perm[i:i + 256]
        za, zb = net(A[idx]), net(B[idx]); lg = za @ zb.T / tau; y = torch.arange(len(idx))
        loss = 0.5 * (nn.functional.cross_entropy(lg, y) + nn.functional.cross_entropy(lg.T, y))
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
    if ep % 50 == 0 or ep == 299:
        log.append({"epoch": ep, "loss": round(tot / n, 4)}); print(log[-1], flush=True)
net.eval()

# ---- measurement on held-out works (whole clips) ----
test = {}
for s in FTE:
    if s not in C:
        continue
    work, var = s.split("__")
    test.setdefault(work, {})[var] = s


def cosd(a, b):
    return 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def eucd(a, b):
    return float(np.linalg.norm(a - b))


reps = {
    "clap": (lambda s: cl(s), cosd),
    "explicit": (lambda s: ex(FTE[s]["whole"]), eucd),
    "learned": (lambda s: net(torch.tensor(inp(s, "whole", FTE))[None])[0].detach().numpy(), cosd),
}
works = sorted(w for w in test if "base" in test[w])
variants = sorted({v for w in works for v in test[w] if v != "base"})
res = {"n_train_halves_pairs": n, "n_test_works": len(works), "train_log": log, "params": sum(p.numel() for p in net.parameters()), "reps": {}}
for name, (f, dist) in reps.items():
    V = {w: {v: f(s) for v, s in test[w].items()} for w in works}
    between = float(np.median([dist(V[a]["base"], V[b]["base"]) for i, a in enumerate(works) for b in works[i + 1:]]))
    rows = {}
    for v in variants:
        ds = [dist(V[w]["base"], V[w][v]) for w in works if v in V[w]]
        rows[v] = round(float(np.median(ds)) / between, 3)
    res["reps"][name] = {"between_median": round(between, 5), "frac": rows, "sensitive": sum(x >= 0.10 for x in rows.values()), "median_frac": round(float(np.median(list(rows.values()))), 3)}
    print(name, res["reps"][name], flush=True)
Path(out).mkdir(parents=True, exist_ok=True)
torch.save(net.state_dict(), Path(out) / "enc.pt")
Path(out, "result.json").write_text(json.dumps(res, indent=1))
