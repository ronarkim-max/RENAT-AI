"""INV-8 (PREREG-INV8.md): RENAT's own learned forward model ranks INV-4 proposals."""
import json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv6 as I6, inv7
from genesis import compose as C, law_task
import torch

KEYS = C.KEYS


class OwnForward:
    def __init__(self, P, rows, nval=20000, seed=0):
        torch.manual_seed(seed); torch.set_num_threads(2); self.P = P
        X = np.array([C.features(P, tuple(r["c"])) for r in rows], np.float32)
        Y = np.array([[I4.VALS[k].index(r["cats"][k]) for k in KEYS] for r in rows])
        rng = random.Random(808); excl = {tuple(k) for k in json.load(open("var/inv4/sets7.json"))["test"]}; ex, _ = I4.excluded()
        XV, YV = [], []
        while len(XV) < nval:
            c = C.random_combo(P, rng); st, d = C.run(P, c)
            if d is not None and (I4.key(law_task.categories(d)) in excl or I4.is_excluded(law_task.categories(d), ex)):
                continue
            XV.append(C.features(P, c)); YV.append(0 if d is None else 1)
        XV = np.array(XV, np.float32); YV = np.array(YV)
        allX = np.concatenate([X, XV]); self.mu = allX.mean(0); self.sd = allX.std(0) + 1e-6
        nn = torch.nn; d_in = X.shape[1]
        self.trunk = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU()); self.cat = nn.Linear(256, 18); self.val = nn.Linear(256, 1)
        params = list(self.trunk.parameters()) + list(self.cat.parameters()) + list(self.val.parameters()); opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4)
        Xt = torch.tensor((X - self.mu) / self.sd); Yt = torch.tensor(Y); XVt = torch.tensor((XV - self.mu) / self.sd); YVt = torch.tensor(YV, dtype=torch.float32)
        F = torch.nn.functional; t0 = time.time(); steps = 2 * len(X) // 512
        for s in range(steps):
            b = torch.randint(0, len(X), (512,)); bv = torch.randint(0, len(XV), (256,))
            lg = self.cat(self.trunk(Xt[b])).view(-1, 6, 3); l1 = F.cross_entropy(lg.reshape(-1, 3), Yt[b].reshape(-1))
            l2 = F.binary_cross_entropy_with_logits(self.val(self.trunk(XVt[bv]))[:, 0], YVt[bv])
            opt.zero_grad(); (l1 + l2).backward(); opt.step()
        self.train_s = round(time.time() - t0); self.valid_rate = float(YV.mean())

    def predict(self, X, want):
        with torch.no_grad():
            h = self.trunk(torch.tensor((np.asarray(X, np.float32) - self.mu) / self.sd))
            lp = torch.log_softmax(self.cat(h).view(-1, 6, 3), -1); idx = torch.tensor([I4.VALS[k].index(want[k]) for k in KEYS])
            pc = lp[:, torch.arange(6), idx].sum(1).exp().numpy(); pv = torch.sigmoid(self.val(h)[:, 0]).numpy()
        return pv, pc

    def acc(self, X, cats):
        with torch.no_grad():
            p = self.cat(self.trunk(torch.tensor((np.asarray(X, np.float32) - self.mu) / self.sd))).view(-1, 6, 3).argmax(-1).numpy()
        Y = np.array([[I4.VALS[k].index(c[k]) for k in KEYS] for c in cats]); return (p == Y).mean(0).round(3).tolist(), float((p == Y).all(1).mean())


def main(out):
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]
    own = OwnForward(P, rows); print(json.dumps({"own_train_s": own.train_s, "valid_rate": own.valid_rate}), flush=True)
    rng = random.Random(0); tab = C.Forward()
    for _ in range(6000):
        c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); tab.add(C.features(P, c), d)
    tab.fit()
    S7 = json.load(open("var/inv4/sets7.json")); U = [inv7.as_cats(k) for k in S7["test"]]
    # diagnostic: accuracy on simulated compositions that realise unseen-8 combos (fresh exploration, seed 4242)
    r = random.Random(4242); Xd, Cd = [], []; uk = {tuple(k) for k in S7["test"]}
    for _ in range(200000):
        c = C.random_combo(P, r); st, d = C.run(P, c)
        if d is not None and I4.key(law_task.categories(d)) in uk:
            Xd.append(C.features(P, c)); Cd.append(law_task.categories(d))
    diag = {"n": len(Xd)}
    if Xd:
        diag["own"] = own.acc(Xd, Cd)
    print(json.dumps({"diag": diag}), flush=True)
    sets = {"strict": ([r_["want"] for r_ in json.load(open(I4.BENCH))["rows"]], 3), "unseen8": (U, 5)}; res = {"diag": diag}
    from scipy.stats import binomtest
    for sn, (W, ns) in sets.items():
        R = []
        for m in ("g", "g-s1", "g-s2"):
            pr = I4.Proposer("var/inv4/" + m, P)
            for ti, w in enumerate(W):
                for s in range(ns):
                    sd = 7919 * s + ti
                    a = I4.inv4_search(pr, P, w, 100, random.Random(sd))["match"] == 1.0
                    b = I6.inv6(pr, tab, P, w, 100, random.Random(sd))["match"] == 1.0
                    c8 = I6.inv6(pr, own, P, w, 100, random.Random(sd))["match"] == 1.0
                    R.append([m, ti, s, a, b, c8])
            print(sn, m, flush=True)
        def st(i, j):
            w_ = sum(x[i] and not x[j] for x in R); l_ = sum(x[j] and not x[i] for x in R); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
        res[sn] = {"pairs": len(R), "exact": {"INV4": sum(x[3] for x in R), "INV6": sum(x[4] for x in R), "INV8": sum(x[5] for x in R)},
                   "INV8>INV4": st(5, 3), "INV8>INV6": st(5, 4), "INV6>INV4": st(4, 3),
                   "per_model": {m: [sum(x[k] for x in R if x[0] == m) for k in (3, 4, 5)] for m in ("g", "g-s1", "g-s2")}, "rows": R}
    json.dump(res, open(out, "w")); print(json.dumps({k: ({x: y for x, y in v.items() if x != "rows"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
