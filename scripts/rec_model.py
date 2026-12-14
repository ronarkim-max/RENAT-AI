"""REC-1: graph-native recursive micro-policy for Table work edits (no language model).

Reads the work graph directly (modules, parameters, connections) and, for an intent, scores every candidate edit
(editable parameter x factor bin). R = one shared message-passing + GRU block applied T times with deep supervision
(TRM/HRM-style latent refinement); F = T separate layers (same compute, more parameters). Trained on hindsight-labelled
single-parameter edits (scripts/rec_data.py).

  PYTHONPATH=. python3 scripts/rec_model.py train <data.jsonl> <out_dir> --arch R|F [--T 8] [--hid 128] [--epochs 30]
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/rec_model.py eval <model_dir> <test_dir> <out.json> [--K 4]
  PYTHONPATH=. python3 scripts/rec_model.py baselines <data.jsonl> <test_dir> <out.json> [--K 4]
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

INTENTS = ["level_moves", "steadier", "brighter", "darker", "wider", "rising_brightness"]
BINS = [-2, -1, 1, 2]
VAL_FROM = 9500  # seeds 9500-9599 are validation; everything else (9000-9499, 10000+) is training
MAX_TRAIN = int(os.environ.get("REC_MAX_TRAIN", "0"))  # REC-1b data-scaling: first N training works by seed


# ------------------------------------------------------------------ featurisation
class Vocab:
    def __init__(self):
        self.mod = {"<unk>": 0}
        self.par = {"<unk>": 0}
        self.dom = {"<unk>": 0}

    def add(self, g, ctrls):
        for n in g["nodes"].values():
            self.mod.setdefault(n["module"], len(self.mod))
            self.dom.setdefault(str(n.get("domain")), len(self.dom))
            for p in n["params"]:
                self.par.setdefault(n["module"] + "." + p, len(self.par))

    def to(self):
        return {"mod": self.mod, "par": self.par, "dom": self.dom}

    @staticmethod
    def frm(d):
        v = Vocab(); v.mod, v.par, v.dom = d["mod"], d["par"], d["dom"]; return v


def sv(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    return math.copysign(math.log1p(abs(x)), x) / 5.0


def encode(g, ctrls, voc):
    ids = sorted(g["nodes"])
    ix = {k: i for i, k in enumerate(ids)}
    mod = torch.tensor([voc.mod.get(g["nodes"][k]["module"], 0) for k in ids])
    dom = torch.tensor([voc.dom.get(str(g["nodes"][k].get("domain")), 0) for k in ids])
    pn, pv, pi = [], [], []  # node parameter bag
    for k in ids:
        n = g["nodes"][k]
        for p, v in n["params"].items():
            pn.append(voc.par.get(n["module"] + "." + p, 0)); pv.append(sv(v)); pi.append(ix[k])
    src, dst = [], []
    for e in g["edges"]:
        a, b = e[0], e[2]
        if a in ix and b in ix:
            src.append(ix[a]); dst.append(ix[b])
    cn, cp, cf = [], [], []
    for c in ctrls:
        nid, pid, v0, lo, hi = c
        cn.append(ix.get(nid, 0)); cp.append(voc.par.get(g["nodes"].get(nid, {}).get("module", "") + "." + pid, 0))
        rng = (hi - lo) if hi > lo else 1.0
        cf.append([sv(v0), (v0 - lo) / rng, sv(hi - lo), float(v0 > 0)])
    return {"mod": mod, "dom": dom, "pn": torch.tensor(pn, dtype=torch.long), "pv": torch.tensor(pv, dtype=torch.float32),
            "pi": torch.tensor(pi, dtype=torch.long), "src": torch.tensor(src, dtype=torch.long), "dst": torch.tensor(dst, dtype=torch.long),
            "cn": torch.tensor(cn, dtype=torch.long), "cp": torch.tensor(cp, dtype=torch.long), "cf": torch.tensor(cf, dtype=torch.float32),
            "n": len(ids)}


# ------------------------------------------------------------------ symbolic prior (B2) as an input for arch "RP"
def prior_table(rows):
    cnt = {}
    for r in rows:
        for e in r["edits"]:
            c = r["ctrls"][e["ctrl"]]; mp = r["graph"]["nodes"][c[0]]["module"] + "." + c[1]
            for it in INTENTS:
                a = cnt.setdefault((mp, e["bin"], it), [0, 0]); a[0] += e["y"][it][2]; a[1] += 1
    return {"|".join([k[0], str(k[1]), k[2]]): v for k, v in cnt.items()}


def prior_logits(g, ctrls, table):
    out = torch.zeros(len(ctrls), len(BINS), len(INTENTS))
    for ci, c in enumerate(ctrls):
        mp = g["nodes"].get(c[0], {}).get("module", "") + "." + c[1]
        for bi, b in enumerate(BINS):
            for j, it in enumerate(INTENTS):
                a = table.get("|".join([mp, str(b), it]), [0, 0]); p_ = (a[0] + 0.1) / (a[1] + 2)
                out[ci, bi, j] = math.log(p_ / (1 - p_))
    return out


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, voc, hid=128, T=8, arch="R"):
        super().__init__()
        self.T, self.arch = T, arch
        self.em = nn.Embedding(len(voc.mod) + 1, hid)
        self.ed = nn.Embedding(len(voc.dom) + 1, hid)
        self.ep = nn.Embedding(len(voc.par) + 1, hid)
        self.pv = nn.Linear(1, hid)
        nblk = 1 if arch in ("R", "RP") else T
        self.mf = nn.ModuleList([nn.Linear(hid, hid) for _ in range(nblk)])
        self.mb = nn.ModuleList([nn.Linear(hid, hid) for _ in range(nblk)])
        self.gru = nn.ModuleList([nn.GRUCell(3 * hid, hid) for _ in range(nblk)])
        self.head = nn.Sequential(nn.Linear(3 * hid + 4, 2 * hid), nn.GELU(), nn.Linear(2 * hid, len(BINS) * len(INTENTS)))
        self.pw = nn.Parameter(torch.tensor(1.0))  # weight of the symbolic prior logit (arch "RP")

    def forward(self, s, all_steps=False):
        x = self.em(s["mod"]) + self.ed(s["dom"])
        if len(s["pn"]):
            x = x.index_add(0, s["pi"], self.ep(s["pn"]) * torch.tanh(self.pv(s["pv"][:, None])))
        h = x
        outs = []
        for t in range(self.T):
            k = 0 if self.arch in ("R", "RP") else t
            mf = torch.zeros_like(h).index_add(0, s["dst"], self.mf[k](h[s["src"]])) if len(s["src"]) else torch.zeros_like(h)
            mb = torch.zeros_like(h).index_add(0, s["src"], self.mb[k](h[s["dst"]])) if len(s["src"]) else torch.zeros_like(h)
            gpool = h.mean(0, keepdim=True).expand_as(h)
            h = self.gru[k](torch.cat([mf + mb, x, gpool], 1), h)
            if all_steps or t == self.T - 1:
                hc = torch.cat([h[s["cn"]], self.ep(s["cp"]), h.mean(0, keepdim=True).expand(len(s["cn"]), -1), s["cf"]], 1)
                o_ = self.head(hc).view(len(s["cn"]), len(BINS), len(INTENTS))
                if "prior" in s:
                    o_ = o_ + self.pw * s["prior"]
                outs.append(o_)
        return outs if all_steps else outs[-1]


# ------------------------------------------------------------------ data
def load_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def targets(r):
    """(ctrl, bin_idx) -> success per intent, mask of observed (ctrl, bin)."""
    nc = len(r["ctrls"])
    y = torch.zeros(nc, len(BINS), len(INTENTS)); m = torch.zeros(nc, len(BINS))
    for e in r["edits"]:
        bi = BINS.index(e["bin"])
        m[e["ctrl"], bi] = 1
        for j, it in enumerate(INTENTS):
            y[e["ctrl"], bi, j] = float(e["y"][it][2])
    return y, m


def train(data, out, arch="R", T=8, hid=128, epochs=30, lr=2e-3, seed=0):
    torch.manual_seed(seed); random.seed(seed); torch.set_num_threads(int(os.environ.get("REC_THREADS", "2")))
    rows = [r for r in load_rows(data) if r["ctrls"] and r["edits"]]
    seen = set(); rows = [r for r in rows if not (r["seed"] in seen or seen.add(r["seed"]))]
    if MAX_TRAIN:
        trs = sorted(r["seed"] for r in rows if r["seed"] < VAL_FROM or r["seed"] >= 10000)
        keep = set(trs[:MAX_TRAIN]) | {r["seed"] for r in rows if VAL_FROM <= r["seed"] < 9600}
        rows = [r for r in rows if r["seed"] in keep]
    voc = Vocab()
    for r in rows:
        voc.add(r["graph"], r["ctrls"])
    tr = [r for r in rows if not (VAL_FROM <= r["seed"] < 9600)]; va = [r for r in rows if VAL_FROM <= r["seed"] < 9600]
    table = prior_table(tr) if arch == "RP" else None
    enc = {}
    for r in rows:
        s_ = encode(r["graph"], r["ctrls"], voc)
        if table is not None:
            s_["prior"] = prior_logits(r["graph"], r["ctrls"], table)
        enc[r["seed"]] = (s_, *targets(r))
    pos = sum(float(enc[r["seed"]][1].sum()) for r in tr); tot = sum(float(enc[r["seed"]][2].sum()) * len(INTENTS) for r in tr)
    pw = torch.tensor(min(30.0, (tot - pos) / max(1.0, pos)))
    net = Net(voc, hid, T, arch)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    nparam = sum(p.numel() for p in net.parameters())
    log, best, t0 = [], -1, time.time()
    Path(out).mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        net.train(); random.shuffle(tr); tl = 0.0
        for r in tr:
            s, y, m = enc[r["seed"]]
            outs = net(s, all_steps=True)
            loss = 0.0
            for k, o in enumerate(outs):  # deep supervision, later steps weigh more
                l = nn.functional.binary_cross_entropy_with_logits(o, y, pos_weight=pw, reduction="none").mean(-1)
                loss = loss + (k + 1) / len(outs) * (l * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += float(loss)
        acc = val_top1(net, va, enc)
        log.append({"epoch": ep, "loss": round(tl / len(tr), 4), "val_top1_hit": acc, "s": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if acc > best:
            best = acc
            torch.save(net.state_dict(), Path(out) / "net.pt")
    if table is not None:
        Path(out, "prior.json").write_text(json.dumps(table))
    Path(out, "meta.json").write_text(json.dumps({"arch": arch, "T": T, "hid": hid, "vocab": voc.to(), "params": nparam, "log": log,
                                                   "best_val": best, "pos_weight": float(pw), "n_train": len(tr), "n_val": len(va)}))


def val_top1(net, va, enc):
    """Validation: among OBSERVED (ctrl, bin) only, does the top-scored one succeed? (hindsight-labelled, no renders)."""
    net.eval(); hit = n = 0
    with torch.no_grad():
        for r in va:
            s, y, m = enc[r["seed"]]
            o = net(s)
            for j in range(len(INTENTS)):
                if y[:, :, j].sum() == 0:
                    continue
                sc = o[:, :, j].masked_fill(m == 0, -1e9)
                i = int(sc.argmax()); hit += float(y.view(-1, len(INTENTS))[i, j]); n += 1
    return round(hit / max(1, n), 4)


# ------------------------------------------------------------------ evaluation on rendered test works
def propose(net, g, ctrls, voc, K, table=None):
    s = encode(g, ctrls, voc)
    if table is not None:
        s["prior"] = prior_logits(g, ctrls, table)
    with torch.no_grad():
        o = net(s)
    res = {}
    for j, it in enumerate(INTENTS):
        flat = o[:, :, j].reshape(-1)
        top = torch.topk(flat, min(K, len(flat))).indices.tolist()
        res[it] = [(i // len(BINS), BINS[i % len(BINS)]) for i in top]
    return res


def eval_test(model_dir, test_dir, out, K=4, scorer=None):
    import wm2_data as D
    import wm2_plan as PL
    import wm3_build as W
    from rec_data import edit_value
    key = json.load(open(Path(test_dir) / "KEY.json"))
    if scorer is None:
        meta = json.loads(Path(model_dir, "meta.json").read_text())
        voc = Vocab.frm(meta["vocab"])
        net = Net(voc, meta["hid"], meta["T"], meta["arch"]); net.load_state_dict(torch.load(Path(model_dir) / "net.pt")); net.eval()
        table = json.loads(Path(model_dir, "prior.json").read_text()) if Path(model_dir, "prior.json").exists() else None
        scorer = lambda g, ctrls, K_: propose(net, g, ctrls, voc, K_, table)  # noqa: E731
    items, t_inf = {}, 0.0
    for seed, k in key.items():
        d = tempfile.mkdtemp(prefix="rece-")
        try:
            w, g, ctrls = PL.make_work(int(seed), d)
            t = time.time(); prop = scorer(g, ctrls, K); t_inf += time.time() - t
            ops_list, idx = [], []
            for it in INTENTS:
                for r, (ci, b) in enumerate(prop[it]):
                    c = ctrls[ci]
                    ops_list.append([{"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, b), 6)}]); idx.append((it, r))
            S = D.render_many(w, ops_list)
            for (it, r), s, ops in zip(idx, S, ops_list):
                j = W.judge(s, k["base"], it) if s is not None else (0.0, False, False)
                items.setdefault(f"{seed}:{it}", []).append({"rank": r, "ops": ops, "judge": list(j)})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    n = len(items)
    top1 = sum(1 for v in items.values() if v[0]["judge"][2])
    topk = sum(1 for v in items.values() if any(x["judge"][2] for x in v))
    rep = {"n": n, "top1_success": top1, "topK_success": topk, "K": K, "infer_s_total": round(t_inf, 3), "items": items}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep))
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}))
    return rep


# ------------------------------------------------------------------ baselines (same data, same featurisation where possible)
def baselines(data, test_dir, out_prefix, K=4):
    rows = [r for r in load_rows(data) if r["ctrls"] and r["edits"] and not (VAL_FROM <= r["seed"] < 9600)]
    seen = set(); rows = [r for r in rows if not (r["seed"] in seen or seen.add(r["seed"]))]
    if MAX_TRAIN:
        rows = sorted(rows, key=lambda r: r["seed"])[:MAX_TRAIN]
    # B2: per-intent success rate of (module.param, bin), Laplace-smoothed
    cnt = {}
    for r in rows:
        for e in r["edits"]:
            c = r["ctrls"][e["ctrl"]]; mp = r["graph"]["nodes"][c[0]]["module"] + "." + c[1]
            for it in INTENTS:
                a = cnt.setdefault((mp, e["bin"], it), [0, 0]); a[0] += e["y"][it][2]; a[1] += 1

    def prior(g, ctrls, K_):
        res = {}
        for it in INTENTS:
            sc = []
            for ci, c in enumerate(ctrls):
                mp = g["nodes"].get(c[0], {}).get("module", "") + "." + c[1]
                for b in BINS:
                    a = cnt.get((mp, b, it), [0, 0]); sc.append(((a[0] + 0.1) / (a[1] + 2), ci, b))
            sc.sort(reverse=True); res[it] = [(ci, b) for _, ci, b in sc[:K_]]
        return res
    eval_test(None, test_dir, out_prefix + "-B2prior.json", K, scorer=prior)
    # B1: ExtraTrees on tabular features of (ctrl, bin, intent) + simple graph context
    from sklearn.ensemble import ExtraTreesClassifier
    voc = Vocab()
    for r in rows:
        voc.add(r["graph"], r["ctrls"])

    def feats(g, ctrls):
        F = []
        deg_in = {}; deg_out = {}; up = {}
        for e in g["edges"]:
            deg_out[e[0]] = deg_out.get(e[0], 0) + 1; deg_in[e[2]] = deg_in.get(e[2], 0) + 1
            up.setdefault(e[2], []).append(g["nodes"].get(e[0], {}).get("module", ""))
        for c in ctrls:
            m = g["nodes"].get(c[0], {}).get("module", "")
            rng = (c[4] - c[3]) or 1.0
            F.append([voc.mod.get(m, 0), voc.par.get(m + "." + c[1], 0), sv(c[2]), (c[2] - c[3]) / rng, deg_in.get(c[0], 0), deg_out.get(c[0], 0),
                      voc.mod.get((up.get(c[0]) or [""])[0], 0), len(g["nodes"]), len(g["edges"])])
        return F
    X, Y = [], []
    for r in rows:
        Fc = feats(r["graph"], r["ctrls"])
        for e in r["edits"]:
            for j, it in enumerate(INTENTS):
                X.append(Fc[e["ctrl"]] + [BINS.index(e["bin"]), j]); Y.append(e["y"][it][2])
    et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=2, random_state=0, class_weight="balanced").fit(np.array(X), np.array(Y))

    def tab(g, ctrls, K_):
        Fc = feats(g, ctrls); res = {}
        for j, it in enumerate(INTENTS):
            Q = [(Fc[ci] + [bi, j], ci, b) for ci in range(len(ctrls)) for bi, b in enumerate(BINS)]
            p = et.predict_proba(np.array([q[0] for q in Q]))[:, 1]
            o = np.argsort(-p)[:K_]; res[it] = [(Q[i][1], Q[i][2]) for i in o]
        return res
    eval_test(None, test_dir, out_prefix + "-B1trees.json", K, scorer=tab)

    def rnd(g, ctrls, K_, _r=random.Random(0)):
        return {it: [(_r.randrange(len(ctrls)), _r.choice(BINS)) for _ in range(K_)] for it in INTENTS}
    eval_test(None, test_dir, out_prefix + "-B0random.json", K, scorer=rnd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("c", nargs="?")
    ap.add_argument("--arch", default="R"); ap.add_argument("--T", type=int, default=8); ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--K", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.a, a.b, a.arch, a.T, a.hid, a.epochs, seed=a.seed)
    elif a.cmd == "eval":
        eval_test(a.a, a.b, a.c, a.K)
    elif a.cmd == "baselines":
        baselines(a.a, a.b, a.c, a.K)
