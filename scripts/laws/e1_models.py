"""E1 models (PREREG-E1 §2): shared surrogate F; A0/A proposer + reranker (INV-4/INV-8 lineage);
step synthesiser S (same architecture for S_B and S_C, only the goal input differs); subgoal model G (C only).
All trained from scratch on var/e1/data.jsonl, PyTorch CPU 2 threads."""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn

import e1_core as E
import inv4 as I4

Fn = torch.nn.functional
DD = 9


def load_rows():
    return [json.loads(l) for l in open(E.OUTDIR / "data.jsonl")]


class Norm:
    def __init__(self, D):
        self.mu = D.mean(0); self.sd = D.std(0) + 1e-6

    def __call__(self, d):
        return (np.asarray(d, np.float32) - self.mu) / self.sd

    def inv(self, z):
        return np.asarray(z) * self.sd + self.mu


def desc_norm(lib):
    return Norm(np.asarray(lib.P.desc, np.float32))


def onehots(a, b, o, s):
    v = np.zeros(13, np.float32); v[a] = 1; v[2 + b] = 1; v[4 + o] = 1; v[10 + s] = 1; return v


# ---------------- shared surrogate F ----------------
class Surrogate(nn.Module):
    """(operand-1 descriptor, operand-2 descriptor, a, b, o, s) -> (result descriptor, P(valid))."""

    def __init__(self, h=256):
        super().__init__(); self.t = nn.Sequential(nn.Linear(2 * DD + 13, h), nn.GELU(), nn.Linear(h, h), nn.GELU()); self.d = nn.Linear(h, DD); self.v = nn.Linear(h, 1)

    def forward(self, x):
        z = self.t(x); return self.d(z), self.v(z)[:, 0]


def f_examples(lib, rows, N):
    X, Y, V = [], [], []
    P = lib.P
    for r in rows:
        st = r["s"]; ds = r["d"]
        for t, step in enumerate(st):
            if t == 0:
                i, a, j, b, o, s = step; d1, d2 = P.desc[i], P.desc[j]
            else:
                a, k, b, o, s = step; d1, d2 = ds[t - 1], P.desc[k]
            valid = t < len(ds)
            X.append(np.concatenate([N(d1), N(d2), onehots(a, b, o, s)])); V.append(float(valid)); Y.append(N(ds[t]) if valid else np.zeros(DD, np.float32))
    return np.array(X, np.float32), np.array(Y, np.float32), np.array(V, np.float32)


def train_F(lib, rows, seed=0, epochs=6):
    torch.manual_seed(seed); torch.set_num_threads(2); N = desc_norm(lib); X, Y, V = f_examples(lib, rows, N)
    rng = np.random.default_rng(seed); idx = rng.permutation(len(X)); nv = min(20000, len(X) // 10); va, tr = idx[:nv], idx[nv:]
    net = Surrogate(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); Xt, Yt, Vt = map(torch.tensor, (X, Y, V)); t0 = time.time()
    for ep in range(epochs):
        p = torch.tensor(rng.permutation(tr))
        for k in range(0, len(p), 1024):
            b = p[k:k + 1024]; pd, pv = net(Xt[b]); m = Vt[b]
            loss = Fn.binary_cross_entropy_with_logits(pv, m) + ((pd - Yt[b]) ** 2).mean(1).mul(m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pd, pv = net(Xt[va]); m = Vt[va].bool(); err = ((pd - Yt[va]) ** 2).mean(1)[m]
        # category agreement of predicted vs true descriptor (in raw units, through law_task.categories)
        from genesis import law_task
        Pd = N.inv(pd[m].numpy()); Td = N.inv(Yt[va][m].numpy()); agree = [E.key(law_task.categories(a_)) == E.key(law_task.categories(b_)) for a_, b_ in zip(Pd, Td)]
        keyacc = np.mean([[x == y for x, y in zip(E.key(law_task.categories(a_)), E.key(law_task.categories(b_)))] for a_, b_ in zip(Pd, Td)], 0)
        acc_v = float(((torch.sigmoid(pv) > 0.5).float() == Vt[va]).float().mean())
    rep = {"rows": len(X), "val": int(nv), "desc_mse_norm": float(err.mean()), "valid_acc": acc_v, "cat6_exact": float(np.mean(agree)),
           "per_key_acc": dict(zip(E.KEYS, np.round(keyacc, 3).tolist())), "train_s": round(time.time() - t0), "params": sum(p.numel() for p in net.parameters())}
    return net, N, rep


class FTool:
    def __init__(self, net, N):
        self.net, self.N = net.eval(), N

    def predict(self, d1, d2s, steps_tail):
        """d1: operand-1 descriptor (raw); d2s [n,9] raw; steps_tail [(a,b,o,s)] -> (desc raw [n,9], pvalid [n])."""
        X = np.array([np.concatenate([self.N(d1), self.N(d2), onehots(*t)]) for d2, t in zip(d2s, steps_tail)], np.float32)
        with torch.no_grad():
            pd, pv = self.net(torch.tensor(X))
        return self.N.inv(pd.numpy()), torch.sigmoid(pv).numpy()


# ---------------- step synthesiser (S_B / S_C) ----------------
class StepNet(nn.Module):
    """Conditioned on (current descriptor or null, goal[18]) proposes the next step.
    Step 1 (null): (i,a) over 2N choices, (j,b) over 2N, (o,s) 18-way. Step k: a' 2-way, (k,b') over 2N, (o,s) 18-way."""

    def __init__(self, n_parts, d=96, h=192):
        super().__init__()
        self.pe = nn.Embedding(n_parts, d); self.pd = nn.Sequential(nn.Linear(DD, d), nn.GELU(), nn.Linear(d, d)); self.side = nn.Embedding(2, d)
        self.ctx = nn.Sequential(nn.Linear(DD + 1 + 18, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.q1 = nn.Linear(h, d); self.qa = nn.Linear(h, 2)
        self.q2 = nn.Sequential(nn.Linear(h + d, h), nn.GELU(), nn.Linear(h, d)); self.h3 = nn.Sequential(nn.Linear(h + 2 * d, h), nn.GELU(), nn.Linear(h, 18))
        self.cur = nn.Linear(DD, d)

    def choices(self, D):
        E_ = self.pe.weight + self.pd(D); return (E_[:, None, :] + self.side.weight[None]).reshape(-1, E_.shape[1])

    def context(self, cur, isnull, goal):
        return self.ctx(torch.cat([cur, isnull[:, None], goal], 1))


def stepnet_logp(net, Ch, cur, isnull, goal, first, second, third):
    """log p of a given step. first: (i*2+a) for null rows, a' for others; second: j*2+b; third: o*3+s."""
    h = net.context(cur, isnull, goal); nl = isnull.bool()
    l1 = net.q1(h) @ Ch.T; la = net.qa(h)
    lp1 = torch.where(nl, torch.log_softmax(l1, -1).gather(1, first[:, None].clamp(max=Ch.shape[0] - 1))[:, 0],
                      torch.log_softmax(la, -1).gather(1, first[:, None].clamp(max=1))[:, 0])
    e1 = torch.where(nl[:, None], Ch[first.clamp(max=Ch.shape[0] - 1)], net.cur(cur) + net.side.weight[first.clamp(max=1)])
    l2 = net.q2(torch.cat([h, e1], 1)) @ Ch.T; lp2 = torch.log_softmax(l2, -1).gather(1, second[:, None])[:, 0]
    e2 = Ch[second]; l3 = net.h3(torch.cat([h, e1, e2], 1)); lp3 = torch.log_softmax(l3, -1).gather(1, third[:, None])[:, 0]
    return lp1 + lp2 + lp3


def stepnet_sample(net, Ch, cur, isnull, goal, n, g):
    """n samples of the next step for ONE state. -> list of (step tuple, logp)."""
    with torch.no_grad():
        h = net.context(cur[None], isnull[None], goal[None]).expand(n, -1)
        if bool(isnull):
            l1 = torch.log_softmax(net.q1(h[:1]) @ Ch.T, -1)[0]; f = torch.multinomial(l1.exp(), n, replacement=True, generator=g); lp = l1[f]; e1 = Ch[f]
        else:
            la = torch.log_softmax(net.qa(h[:1]), -1)[0]; f = torch.multinomial(la.exp(), n, replacement=True, generator=g); lp = la[f]
            e1 = net.cur(cur[None]).expand(n, -1) + net.side.weight[f]
        l2 = torch.log_softmax(net.q2(torch.cat([h, e1], 1)) @ Ch.T, -1); sc = torch.multinomial(l2.exp(), 1, generator=g)[:, 0]; lp = lp + l2.gather(1, sc[:, None])[:, 0]
        l3 = torch.log_softmax(net.h3(torch.cat([h, e1, Ch[sc]], 1)), -1); th = torch.multinomial(l3.exp(), 1, generator=g)[:, 0]; lp = lp + l3.gather(1, th[:, None])[:, 0]
    out = {}
    for f_, s_, t_, v in zip(f.tolist(), sc.tolist(), th.tolist(), lp.tolist()):
        st = (f_ // 2, f_ % 2, s_ // 2, s_ % 2, t_ // 3, t_ % 3) if bool(isnull) else (f_, s_ // 2, s_ % 2, t_ // 3, t_ % 3)
        if st not in out or v > out[st]:
            out[st] = v
    return sorted(out.items(), key=lambda x: -x[1])


# ---------------- subgoal model G (C only) ----------------
class Subgoal(nn.Module):
    def __init__(self, K=4, h=192):
        super().__init__(); self.K = K; self.t = nn.Sequential(nn.Linear(DD + 1 + 18, h), nn.GELU(), nn.Linear(h, h), nn.GELU()); self.o = nn.Linear(h, K * (1 + 2 * DD))

    def forward(self, cur, isnull, w):
        z = self.o(self.t(torch.cat([cur, isnull[:, None], w], 1))).view(-1, self.K, 1 + 2 * DD)
        return z[..., 0], z[..., 1:1 + DD], z[..., 1 + DD:].clamp(-5, 3)

    def nll(self, cur, isnull, w, y):
        pi, mu, ls = self(cur, isnull, w); lp = -0.5 * (((y[:, None] - mu) / ls.exp()) ** 2).sum(-1) - ls.sum(-1) - 0.5 * DD * math.log(2 * math.pi)
        return -torch.logsumexp(torch.log_softmax(pi, -1) + lp, -1)

    def sample(self, cur, isnull, w, k, g):
        with torch.no_grad():
            pi, mu, ls = self(cur[None], isnull[None], w[None]); comp = torch.multinomial(torch.softmax(pi[0], -1), k, replacement=True, generator=g)
            return mu[0, comp] + ls[0, comp].exp() * torch.randn(k, DD, generator=g)


def step_rows(rows, N):
    """Hindsight rows for S and G: (cur desc or null, final cats (w), next desc (subgoal target), step)."""
    R = []
    for r in rows:
        if r.get("inv"):
            continue
        ds, ks, st = r["d"], r["k"], r["s"]
        for final in range(len(ds)):  # every prefix ending at a valid result is a trajectory labelled by that result
            w = I4.cat_vec(dict(zip(E.KEYS, ks[final])))
            for t in range(final + 1):
                cur = N(ds[t - 1]) if t > 0 else np.zeros(DD, np.float32)
                R.append((cur, float(t == 0), w, N(ds[t]), tuple(st[t])))
    return R


def step_targets(step):
    if len(step) == 6:
        i, a, j, b, o, s = step; return 2 * i + a, 2 * j + b, 3 * o + s
    a, k, b, o, s = step; return a, 2 * k + b, 3 * o + s


def train_step(lib, R, goal_kind, seed, epochs, max_s=45 * 60):
    """goal_kind 'w' (S_B: final wish) or 'd' (S_C: next descriptor, padded to 18)."""
    torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed)
    net = StepNet(lib.n); D = torch.tensor(desc_norm(lib)(lib.P.desc))
    cur = torch.tensor(np.stack([x[0] for x in R])); isn = torch.tensor([x[1] for x in R], dtype=torch.float32)
    goal = torch.tensor(np.stack([x[2] for x in R])) if goal_kind == "w" else torch.tensor(np.pad(np.stack([x[3] for x in R]), ((0, 0), (0, 18 - DD))))
    T = torch.tensor([step_targets(x[4]) for x in R]); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); t0 = time.time(); hist = []
    for ep in range(epochs):
        p = torch.tensor(rng.permutation(len(R))); tot = 0.0
        for k in range(0, len(p), 512):
            b = p[k:k + 512]; Ch = net.choices(D); lp = stepnet_logp(net, Ch, cur[b], isn[b], goal[b], T[b, 0], T[b, 1], T[b, 2]); loss = -lp.mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
            if time.time() - t0 > max_s:
                break
        hist.append(round(tot / len(R), 4))
        if time.time() - t0 > max_s:
            break
    return net, {"loss": hist, "train_s": round(time.time() - t0), "params": sum(p.numel() for p in net.parameters())}


def train_G(R, seed, epochs, max_s=45 * 60):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); G = Subgoal()
    cur = torch.tensor(np.stack([x[0] for x in R])); isn = torch.tensor([x[1] for x in R], dtype=torch.float32); w = torch.tensor(np.stack([x[2] for x in R])); y = torch.tensor(np.stack([x[3] for x in R]))
    opt = torch.optim.AdamW(G.parameters(), 2e-3, weight_decay=1e-4); t0 = time.time(); hist = []
    for ep in range(epochs):
        p = torch.tensor(rng.permutation(len(R))); tot = 0.0
        for k in range(0, len(p), 1024):
            b = p[k:k + 1024]; loss = G.nll(cur[b], isn[b], w[b], y[b]).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
        hist.append(round(tot / len(R), 4))
        if time.time() - t0 > max_s:
            break
    return G, {"nll": hist, "train_s": round(time.time() - t0), "params": sum(p.numel() for p in G.parameters())}
