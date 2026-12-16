"""INV-13 (PREREG-INV13.md): abstract behaviour-space planning + grounding."""
import json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import inv4 as I4, inv7, inv8
from genesis import compose as C, law_task
torch.set_num_threads(2)
KEYS = C.KEYS


def sig_vec(cats):
    return I4.cat_vec(cats)  # 18-dim one-hot of the 6 categories


class Comb(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.f = torch.nn.Sequential(torch.nn.Linear(18 + 18 + 2 + 6 + 3, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 18))

    def forward(self, x):
        return torch.log_softmax(self.f(x).view(-1, 6, 3), -1)


def enc(sA, sB, a, b, o, s):
    x = np.zeros(47, np.float32); x[:18] = sA; x[18:36] = sB; x[36] = a; x[37] = b; x[38 + o] = 1; x[44 + s] = 1; return x


def train(P, sigs, rows, seed, steps=6000):
    torch.manual_seed(seed); X = np.stack([enc(sigs[r["c"][0]], sigs[r["c"][2]], *r["c"][1:2], r["c"][3], r["c"][4], r["c"][5]) for r in rows])
    Y = np.array([[I4.VALS[k].index(r["cats"][k]) for k in KEYS] for r in rows]); X, Y = torch.tensor(X), torch.tensor(Y)
    m = Comb(); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    for s in range(steps):
        b = torch.randint(0, len(X), (512,)); lp = m(X[b]); loss = -lp.gather(2, Y[b][:, :, None]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


def plan(m, sig_list, want, top=4000):
    S = torch.tensor(np.stack([sig_vec(dict(zip(KEYS, s))) for s in sig_list])); n = len(sig_list)
    idx = torch.tensor([I4.VALS[k].index(want[k]) for k in KEYS]); best = []
    with torch.no_grad():
        for a in (0, 1):
            for b in (0, 1):
                for o in range(6):
                    for s in range(3):
                        tail = torch.zeros(n * n, 11); tail[:, 0] = a; tail[:, 1] = b; tail[:, 2 + o] = 1; tail[:, 8 + s] = 1
                        X = torch.cat([S.repeat_interleave(n, 0), S.repeat(n, 1), tail], 1)
                        sc = m(X)[:, torch.arange(6), idx].sum(1)
                        v, k = torch.topk(sc, min(top, len(sc)))
                        best += [(float(vv), int(kk) // n, a, int(kk) % n, b, o, s) for vv, kk in zip(v, k)]
    best.sort(key=lambda x: -x[0]); return best[:top]


def inv13(m, P, by_sig, sig_list, want, rng, budget=100):
    tried = set(); sims = 0
    for _, iA, a, iB, b, o, s in plan(m, sig_list, want):
        A, B = by_sig[sig_list[iA]], by_sig[sig_list[iB]]
        for _ in range(3):
            c = (rng.choice(A), a, rng.choice(B), b, o, s)
            if c not in tried:
                break
        if c in tried:
            continue
        tried.add(c); st, d = C.run(P, c); sims += 1
        if d is not None and C.match(want, law_task.categories(d)) == 1.0:
            return True
        if sims >= budget:
            return False
    return False


def main(out):
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws)
    sigs = [sig_vec(law_task.categories(d)) for d in P.desc]; keys = [I4.key(law_task.categories(d)) for d in P.desc]
    by = {}
    for i, k in enumerate(keys):
        by.setdefault(k, []).append(i)
    sig_list = sorted(by)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]; rows = [r for r in rows if r["c"][0] != "m"]
    rr = random.Random(3); rr.shuffle(rows); val = rows[:5000]; trn = rows[5000:]
    models = []
    for sd in range(3):
        t0 = time.time(); m = train(P, sigs, trn, sd); models.append(m)
        Xv = torch.tensor(np.stack([enc(sigs[r["c"][0]], sigs[r["c"][2]], r["c"][1], r["c"][3], r["c"][4], r["c"][5]) for r in val])); Yv = np.array([[I4.VALS[k].index(r["cats"][k]) for k in KEYS] for r in val])
        with torch.no_grad():
            pr = m(Xv).argmax(-1).numpy()
        print(json.dumps({"seed": sd, "train_s": round(time.time() - t0), "val_per_key": (pr == Yv).mean(0).round(3).tolist(), "val_all6": round(float((pr == Yv).all(1).mean()), 3)}), flush=True)
    own = inv8.OwnForward(P, [json.loads(l) for l in open("var/inv4/data.jsonl")])
    S7 = json.load(open("var/inv4/sets7.json")); sets = {"unseen8": ([inv7.as_cats(k) for k in S7["test"]], 5), "strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3)}
    from scipy.stats import binomtest
    import inv12
    res = {}
    for sn, (W, ns) in sets.items():
        R = []
        for mi, mn in enumerate(("g", "g-s1", "g-s2")):
            pr = I4.Proposer("var/inv4/" + mn, P)
            for ti, w in enumerate(W):
                for s in range(ns):
                    sd = 7919 * s + ti
                    a4 = I4.inv4_search(pr, P, w, 100, random.Random(sd))["match"] == 1.0
                    a8 = inv12.rank_search(pr.propose(w, 500, samples=6000, rng=random.Random(sd)), own, P, w)
                    a13 = inv13(models[mi], P, by, sig_list, w, random.Random(sd))
                    R.append([mn, ti, s, a4, a8, a13])
            print(sn, mn, [sum(x[k] for x in R if x[0] == mn) for k in (3, 4, 5)], flush=True)

        def st(i, j):
            w_ = sum(x[i] and not x[j] for x in R); l_ = sum(x[j] and not x[i] for x in R); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
        res[sn] = {"pairs": len(R), "exact": {"INV4": sum(x[3] for x in R), "INV8": sum(x[4] for x in R), "INV13": sum(x[5] for x in R)}, "INV13>INV4": st(5, 3), "INV13>INV8": st(5, 4), "rows": R}
    json.dump(res, open(out, "w")); print(json.dumps({k: {x: y for x, y in v.items() if x != "rows"} for k, v in res.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
