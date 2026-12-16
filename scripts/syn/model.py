"""SYN-1: a joint program <-> sound representation (Synth-JEPA / PEACE pattern, own small weights) and render-free
program search inside it.
- ProgEnc: typed tree encoder over INV-2 Faust expression trees (structure incl. feedback/physical-model/reverb nodes,
  continuous params, time-varying freq specs), bottom-up message passing by depth level (batched).
- AudEnc: small CNN over stereo (mid/side) log-mel.
- Pred: ProgEnc -> audio-embedding space. Trained with symmetric InfoNCE + MSE (to the stop-grad audio embedding).
- Search: evolution over program trees (faust_qd mutation operators + subtree crossover) scored by the predictor only
  (no renders); the top-k distinct programs are rendered once for verification.
  train:  python3 scripts/syn/model.py train <out_dir> <shard_prefix>...   (shards = gen.py outputs)
"""
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TYPES = ["osc", "saw", "square", "tri", "noise", "ks", "fm", "imp", "sine", "marimba", "modal", "pluck",
         "mul", "add", "lp", "hp", "bp", "dist", "delay", "am", "comb", "reson", "rev", "comp", "phaser", "wah",
         "f:c", "f:lfo", "f:lfn", "root"]
TI = {t: i for i, t in enumerate(TYPES)}
MAXP, MAXC = 5, 3


def flatten(expr, width):
    """expr tree -> (types[N], params[N,MAXP], pmask[N,MAXP], parent[N], slot[N], depth[N]); node 0 = root."""
    T, P, M, par, slot, dep = [], [], [], [], [], []

    def add(t, ps, p, s, d):
        T.append(TI[t]); v = np.zeros(MAXP, np.float32); m = np.zeros(MAXP, np.float32)
        for j, x in enumerate(ps[:MAXP]):
            v[j] = math.asinh(x) / 3.0; m[j] = 1.0
        P.append(v); M.append(m); par.append(p); slot.append(s); dep.append(d)
        return len(T) - 1

    def walk(e, p, s, d):
        if isinstance(e, (list, tuple)) and e and e[0] in ("c", "lfo", "lfn") and (len(e) < 2 or not isinstance(e[1], (list, tuple))):
            add("f:" + e[0], [float(x) for x in e[1:]], p, s, d); return
        t = e[0]; nums = [float(x) for x in e[1:] if isinstance(x, (int, float))]
        me = add(t, nums, p, s, d); k = 0
        for x in e[1:]:
            if isinstance(x, (list, tuple)):
                walk(x, me, min(k, MAXC - 1), d + 1); k += 1
    r = add("root", [width], -1, 0, 0)
    walk(expr, r, 0, 1)
    return np.array(T), np.stack(P), np.stack(M), np.array(par), np.array(slot), np.array(dep)


def batch_trees(trees):
    """list of flatten() outputs -> concatenated tensors + root index per tree."""
    T, P, M, par, slot, dep, roots, off = [], [], [], [], [], [], [], 0
    for t in trees:
        n = len(t[0]); T.append(t[0]); P.append(t[1]); M.append(t[2])
        par.append(np.where(t[3] >= 0, t[3] + off, -1)); slot.append(t[4]); dep.append(t[5]); roots.append(off); off += n
    c = np.concatenate
    return (torch.tensor(c(T)), torch.tensor(c(P)), torch.tensor(c(M)), torch.tensor(c(par)), torch.tensor(c(slot)),
            torch.tensor(c(dep)), torch.tensor(roots))


class ProgEnc(nn.Module):
    def __init__(self, d=192, out=256):
        super().__init__()
        self.te = nn.Embedding(len(TYPES), d); self.pp = nn.Linear(2 * MAXP, d)
        self.slot = nn.Parameter(torch.randn(MAXC, d, d) * (1 / math.sqrt(d)))
        self.up = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)); self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, out))

    def forward(self, B):
        T, P, M, par, slot, dep, roots = B
        x = self.te(T) + self.pp(torch.cat([P * M, M], 1))
        h = x.clone(); agg = torch.zeros_like(x)
        for d in range(int(dep.max()), -1, -1):  # bottom-up: a node is final once all deeper nodes are
            idx = (dep == d).nonzero(as_tuple=True)[0]
            hd = self.norm(x[idx] + self.up(torch.cat([x[idx], agg[idx]], 1)))
            h = h.index_copy(0, idx, hd)
            ch = idx[par[idx] >= 0]
            if len(ch):
                msg = torch.einsum("nd,nde->ne", h[ch], self.slot[slot[ch]])
                agg = agg.index_add(0, par[ch], msg)
        return self.head(h[roots])


class AudEnc(nn.Module):
    def __init__(self, out=256):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(), nn.MaxPool2d(2))
        self.pool = nn.AvgPool2d((1, 2))  # 186 frames (21 ms hop) -> 93 (43 ms): CPU budget
        self.c = nn.Sequential(blk(2, 16), blk(16, 32), blk(32, 64), blk(64, 96))  # 64 mel -> 4
        self.head = nn.Sequential(nn.Linear(96 * 4 * 2, 512), nn.GELU(), nn.Linear(512, out))

    def forward(self, m):  # m: [B,2,64,T] normalised
        z = self.c(self.pool(m))  # [B,96,4,T/32]
        z = torch.cat([z.mean(-1), z.std(-1)], -1).flatten(1)  # time-pooled statistics, keeps temporal variance
        return self.head(z)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.P, self.A = ProgEnc(), AudEnc()
        self.pred = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
        self.t = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def za(self, m):
        return nn.functional.normalize(self.A(m), dim=-1)

    def zp(self, B):
        return nn.functional.normalize(self.pred(self.P(B)), dim=-1)


def load_shards(prefixes):
    rows, mels = [], []
    for p in prefixes:
        R = [json.loads(l) for l in open(p + ".jsonl")]
        A = np.load(p + ".npy", mmap_mode="r")
        for r in R:
            if r["ok"]:
                rows.append(r); mels.append((p, r["k"]))
    return rows, mels


def train(out, prefixes, epochs=12, bs=128, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    rows, idx = load_shards(prefixes)
    arrs = {p: np.load(p + ".npy") for p in prefixes}
    X = np.concatenate([arrs[p] for p in prefixes])  # float16 kept: 45 k rows as float32 would be ~4 GB (OOM 12-16)
    sub = X[np.random.default_rng(1).choice(len(X), min(2000, len(X)), replace=False)].astype(np.float32)
    mu, sd = float(sub.mean()), float(sub.std()); del arrs
    init = os.environ.get("SYN_INIT")  # fine-tune from an earlier model: keep its normalisation
    if init:
        im = json.loads(Path(init, "meta.json").read_text()); mu, sd = im["mu"], im["sd"]
    trees = [flatten(r["expr"], r["width"]) for r in rows]
    n = len(rows); nv = max(256, n // 20); perm = np.random.permutation(n); va, tr = perm[:nv], perm[nv:]
    net = Joint()
    if init:
        net.load_state_dict(torch.load(Path(init) / "net.pt"))
    lr = float(os.environ.get("SYN_LR", "1e-3"))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); log = []; t0 = time.time()
    steps = epochs * (len(tr) // bs) + 10; sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)

    def step(b, train_=True):
        m = torch.tensor((X[b].astype(np.float32) - mu) / sd); B = batch_trees([trees[i] for i in b])
        za, zp = net.za(m), net.zp(B)
        lg = za @ zp.T * net.t.exp().clamp(max=100); y = torch.arange(len(b))
        nce = 0.5 * (nn.functional.cross_entropy(lg, y) + nn.functional.cross_entropy(lg.T, y))
        mse = ((zp - za.detach()) ** 2).sum(-1).mean()
        acc = float((lg.argmax(1) == y).float().mean())
        return nce + mse, acc
    # SYN-1b: rows sharing a group id (a base program and its mutants, gen.py nb mode) stay in the same batch, so the
    # contrastive loss must separate near-miss programs (hard negatives); rows without a group are singletons.
    gid = [(p_, r.get("g", -1 - j)) for j, (r, (p_, _)) in enumerate(zip(rows, idx))]
    trs = set(tr.tolist())

    def batches():
        groups = {}
        for j in trs:
            groups.setdefault(gid[j], []).append(j)
        G = list(groups.values()); np.random.shuffle(G); flat = [j for g_ in G for j in g_]
        return [np.array(flat[i:i + bs]) for i in range(0, len(flat) - bs + 1, bs)]
    Path(out).mkdir(parents=True, exist_ok=True); ck = Path(out) / "ckpt.pt"; start = 0
    if ck.exists():  # resume exactly after the last finished epoch (sandbox restarts / PC sleep cost at most one epoch)
        c = torch.load(ck, weights_only=False); net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        log = c["log"]; start = c["epoch"] + 1; np.random.set_state(c["np_rng"]); torch.set_rng_state(c["torch_rng"])
        print(json.dumps({"resumed_after_epoch": c["epoch"]}), flush=True)
    for ep in range(start, epochs):
        net.train(); tl = 0
        for b in batches():
            loss, _ = step(b); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tl += float(loss.detach())
        net.eval()
        with torch.no_grad():
            vl, va_acc = step(va[:256], False)
        log.append({"epoch": ep, "train": round(tl / max(1, len(tr) // bs), 4), "val": round(float(vl), 4), "val_r1_in256": round(va_acc, 3), "s": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "log": log,
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, str(ck) + ".tmp")
        Path(str(ck) + ".tmp").replace(ck)
    torch.save(net.state_dict(), Path(out) / "net.pt")
    Path(out, "meta.json").write_text(json.dumps({"mu": mu, "sd": sd, "shards": prefixes, "n": n, "log": log,
                                                  "params": sum(p.numel() for p in net.parameters())}))


if __name__ == "__main__" and sys.argv[1] == "train":
    torch.set_num_threads(int(os.environ.get("SYN_THREADS", "1")))
    train(sys.argv[2], sys.argv[3:], epochs=int(os.environ.get("SYN_EPOCHS", "12")))
