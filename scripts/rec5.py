"""REC-5: voice-targeted goal edits — topology determines the answer by construction.
A work has 2-3 voices summed by `vmix` (in1..in3). The goal names a voice only by its MIX INPUT PORT ("the voice on
vmix.in2") and gives target features for that voice's solo render (other voices muted via vmix gains). The model must find
which parameters lie on the path that feeds that port. Per-parameter (LOCAL) or port-blind graph models cannot know it.

  data:  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/rec5.py data <out.jsonl> <seed_a> <seed_b> [K=16]
  train: PYTHONPATH=. python3 scripts/rec5.py train <data.jsonl> <out_dir> --arch PORT|NOPORT|LOCAL [--epochs 20]
  test:  ... rec5.py maketest <out.json> <seed_a> <seed_b>    (fresh works; hidden edits not stored)
  eval:  ... rec5.py eval <model_dir|bdir|rand> <test.json> <out.json> [--data train.jsonl]
"""
import argparse
import json
import math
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
from rec_model import BINS, Vocab, sv  # noqa: E402
from rec2 import GF, LEVEL_TOL, TOL, fdelta  # noqa: E402

VAL = (15500, 15600)


def voices(g):
    """mix input port index -> True for connected vmix inputs."""
    return sorted(int(e[3][2:]) for e in g["edges"] if e[2] == "vmix" and e[3].startswith("in"))


def solo_ops(g, k, extra):
    vs = voices(g)
    return [{"op": "setParam", "node": "vmix", "param": f"g{j}", "value": 0.0} for j in vs if j != k] + extra


def ok5(s, base_k, goal, others_after, others_base):
    if s is None:
        return False
    if abs(s["level_db"] - base_k["level_db"]) > LEVEL_TOL:
        return False
    for f, tgt in goal.items():
        kind, t = TOL[f]
        if (abs(s[f] - tgt) > t * max(abs(tgt), 1e-3)) if kind == "rel" else (abs(s[f] - tgt) > t):
            return False
    for a, b in zip(others_after, others_base):  # the other voices must stay the same (level within 1 dB, brightness 10%)
        if a is None or abs(a["level_db"] - b["level_db"]) > 1.0 or abs(a["bright_hz"] - b["bright_hz"]) > 0.1 * max(b["bright_hz"], 1):
            return False
    return True


def data(out, a, b, k=16):
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    rng = np.random.default_rng(a)
    with open(out, "a") as f:
        for seed in range(a, b):
            d = tempfile.mkdtemp(prefix="rec5-")
            try:
                w, g, ctrls = PL.make_work(seed, d)
                vs = voices(g)
                cs = [i for i, c in enumerate(ctrls) if c[0] != "vmix"]
                if len(vs) < 2 or not cs:
                    continue
                edits = [(int(rng.choice(cs)), int(rng.choice(BINS))) for _ in range(k)]
                ops_list = [solo_ops(g, v, []) for v in vs]
                for ci, bb in edits:
                    c = ctrls[ci]; op = {"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, bb), 6)}
                    ops_list += [solo_ops(g, v, [op]) for v in vs]
                S = D.render_many(w, ops_list)
                nv = len(vs); base = {v: S[i] for i, v in enumerate(vs)}
                if any(x is None for x in base.values()):
                    continue
                E = []
                for j, (ci, bb) in enumerate(edits):
                    E.append({"ctrl": ci, "bin": bb, "solo": {str(v): S[nv + j * nv + i] for i, v in enumerate(vs)}})
                f.write(json.dumps({"seed": seed, "graph": g, "ctrls": ctrls, "voices": vs, "base": {str(v): base[v] for v in vs}, "edits": E}) + "\n"); f.flush()
                print(seed, nv, len(E), flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ port-aware encoding
class PVocab(Vocab):
    def __init__(self):
        super().__init__(); self.port = {"<unk>": 0}

    def add(self, g, ctrls):
        super().add(g, ctrls)
        for e in g["edges"]:
            self.port.setdefault(e[1], len(self.port)); self.port.setdefault(e[3], len(self.port))

    def to(self):
        d = super().to(); d["port"] = self.port; return d

    @staticmethod
    def frm(d):
        v = PVocab(); v.mod, v.par, v.dom, v.port = d["mod"], d["par"], d["dom"], d["port"]; return v


def encode5(g, ctrls, voc, target_port):
    from rec_model import encode
    s = encode(g, ctrls, voc)
    ids = sorted(g["nodes"]); ix = {k: i for i, k in enumerate(ids)}
    sp, dp = [], []
    for e in g["edges"]:
        if e[0] in ix and e[2] in ix:
            sp.append(voc.port.get(e[1], 0)); dp.append(voc.port.get(e[3], 0))
    s["sp"] = torch.tensor(sp, dtype=torch.long); s["dp"] = torch.tensor(dp, dtype=torch.long)
    s["tnode"] = ix.get("vmix", 0); s["tport"] = voc.port.get(f"in{target_port}", 0)
    return s


class Net5(nn.Module):
    def __init__(self, voc, hid=128, T=8, arch="PORT"):
        super().__init__()
        self.T, self.arch = T, arch
        self.em = nn.Embedding(len(voc.mod) + 1, hid); self.ed = nn.Embedding(len(voc.dom) + 1, hid)
        self.ep = nn.Embedding(len(voc.par) + 1, hid); self.pv = nn.Linear(1, hid)
        self.pe = nn.Embedding(len(voc.port) + 1, hid)
        self.ob = nn.Sequential(nn.Linear(13, hid), nn.GELU(), nn.Linear(hid, hid))
        nb = T if arch == "PORTF" else 1  # PORTF: T separate blocks (non-recursive), else one shared block applied T times
        self.mf = nn.ModuleList([nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Linear(hid, hid)) for _ in range(nb)])
        self.mb = nn.ModuleList([nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Linear(hid, hid)) for _ in range(nb)])
        self.gru = nn.ModuleList([nn.GRUCell(4 * hid, hid) for _ in range(nb)])
        self.head = nn.Sequential(nn.Linear(4 * hid + 4, 2 * hid), nn.GELU(), nn.Linear(2 * hid, len(BINS)))

    def forward(self, s, o):
        x = self.em(s["mod"]) + self.ed(s["dom"])
        if len(s["pn"]):
            x = x.index_add(0, s["pi"], self.ep(s["pn"]) * torch.tanh(self.pv(s["pv"][:, None])))
        # the goal names a voice by its mix input port: mark the vmix node with that port's embedding
        flag = torch.zeros_like(x); flag[s["tnode"]] = self.pe(torch.tensor(s["tport"]))
        x = x + flag
        gv = self.ob(o)[None]; go = gv.expand(x.shape[0], -1); h = x
        src, dst = s["src"], s["dst"]
        if self.arch == "LOCAL":
            src, dst = src[:0], dst[:0]
        zp = torch.zeros(len(src), x.shape[1])
        psrc = self.pe(s["sp"]) if self.arch in ("PORT", "PORTF") else zp
        pdst = self.pe(s["dp"]) if self.arch in ("PORT", "PORTF") else zp
        for t in range(self.T):
            k = t if self.arch == "PORTF" else 0
            z = torch.zeros_like(h)
            mf = z.index_add(0, dst, self.mf[k](torch.cat([h[src], psrc, pdst], 1))) if len(src) else z
            mb = z.index_add(0, src, self.mb[k](torch.cat([h[dst], pdst, psrc], 1))) if len(src) else z
            pool = torch.zeros_like(h) if self.arch == "LOCAL" else h.mean(0, keepdim=True).expand_as(h)
            h = self.gru[k](torch.cat([mf + mb, x, pool, go], 1), h)
        gp = torch.zeros(len(s["cn"]), h.shape[1]) if self.arch == "LOCAL" else h.mean(0, keepdim=True).expand(len(s["cn"]), -1)
        return self.head(torch.cat([h[s["cn"]], self.ep(s["cp"]), gv.expand(len(s["cn"]), -1), gp, s["cf"]], 1))


def obs5(base_k, goal):
    v = [sv(base_k[f]) for f in GF] + [sv(base_k["level_db"])]
    g = [fdelta(f, base_k[f], goal[f]) if f in goal else 0.0 for f in GF] + [1.0 if f in goal else 0.0 for f in GF]
    return torch.tensor(v + g, dtype=torch.float32)


def episodes5(r, rng, per=6):
    out = []
    E = [e for e in r["edits"]]
    for _ in range(per):
        e = rng.choice(E); k = str(rng.choice(r["voices"])); s = e["solo"][k]; b = r["base"][k]
        if s is None or abs(s["level_db"] - b["level_db"]) > LEVEL_TOL:
            continue
        dd = sorted(GF, key=lambda f: -abs(fdelta(f, b[f], s[f])))[:2]
        if max(abs(fdelta(f, b[f], s[f])) for f in dd) < 0.15:
            continue
        goal = {f: s[f] for f in dd}
        y = torch.zeros(len(r["ctrls"]), len(BINS)); m = torch.zeros(len(r["ctrls"]), len(BINS))
        others = [v for v in r["voices"] if str(v) != k]
        for e2 in E:
            bi = BINS.index(e2["bin"]); m[e2["ctrl"], bi] = 1
            y[e2["ctrl"], bi] = float(ok5(e2["solo"][k], b, goal, [e2["solo"][str(v)] for v in others], [r["base"][str(v)] for v in others]))
        out.append((int(k), obs5(b, goal), y, m))
    return out


def load5(paths):
    rows, seen = [], set()
    for p in paths.split(","):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r["seed"] not in seen:
                    seen.add(r["seed"]); rows.append(r)
    return rows


def train(data_p, out, arch, epochs=20, seed=0, T=8):
    import os
    torch.manual_seed(seed); torch.set_num_threads(int(os.environ.get("REC_THREADS", "1")))
    rows = load5(data_p); voc = PVocab()
    for r in rows:
        voc.add(r["graph"], r["ctrls"])
    tr = [r for r in rows if not (VAL[0] <= r["seed"] < VAL[1])]; va = [r for r in rows if VAL[0] <= r["seed"] < VAL[1]]
    rngv = random.Random(1); vep = {r["seed"]: episodes5(r, rngv, 6) for r in va}
    net = Net5(voc, T=T, arch=arch); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = random.Random(seed); log, best, t0 = [], -1.0, time.time(); Path(out).mkdir(parents=True, exist_ok=True)
    encs = {}
    for ep in range(epochs):
        net.train(); rng.shuffle(tr); tl = 0.0
        for r in tr:
            for k, o, y, m in episodes5(r, rng, 6):
                key = (r["seed"], k)
                if key not in encs:
                    encs[key] = encode5(r["graph"], r["ctrls"], voc, k)
                lo = net(encs[key], o)
                l = nn.functional.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(10.0), reduction="none")
                loss = (l * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += float(loss.detach())
        net.eval(); hit = n = 0
        with torch.no_grad():
            for r in va:
                for k, o, y, m in vep[r["seed"]]:
                    if y.sum() == 0:
                        continue
                    sc = net(encode5(r["graph"], r["ctrls"], voc, k), o).masked_fill(m == 0, -1e9); hit += float(y.view(-1)[int(sc.argmax())]); n += 1
        acc = round(hit / max(1, n), 4); log.append({"epoch": ep, "loss": round(tl / max(1, len(tr)), 4), "val_top1_hit": acc, "n_val": n, "s": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if acc > best:
            best = acc; torch.save(net.state_dict(), Path(out) / "net.pt")
    Path(out, "meta.json").write_text(json.dumps({"arch": arch, "T": T, "vocab": voc.to(), "params": sum(p.numel() for p in net.parameters()), "log": log, "best_val": best,
                                                   "n_train": len(tr)}))


def maketest(out, a, b, seed=33, only_mod=False):
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    rng = np.random.default_rng(seed); T = []
    for sd in range(a, b):
        d = tempfile.mkdtemp(prefix="rec5t-")
        try:
            w, g, ctrls = PL.make_work(sd, d); vs = voices(g)
            cs = [i for i, c in enumerate(ctrls) if c[0] != "vmix"]
            if only_mod:  # REC-6: hidden edits only on modulator sources (m*, chance/envelope/LFO): long paths to the voice
                cs = [i for i in cs if ctrls[i][0].startswith("m") and not ctrls[i][0].startswith("mr")]
            if len(vs) < 2 or not cs:
                continue
            hidden = [(int(rng.choice(cs)), int(rng.choice(BINS))) for _ in range(6)]
            ops_list = [solo_ops(g, v, []) for v in vs]
            for ci, bb in hidden:
                c = ctrls[ci]; op = {"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, bb), 6)}
                ops_list += [solo_ops(g, v, [op]) for v in vs]
            S = D.render_many(w, ops_list); nv = len(vs); base = {v: S[i] for i, v in enumerate(vs)}
            n = 0
            for j in range(len(hidden)):
                solo = {v: S[nv + j * nv + i] for i, v in enumerate(vs)}
                ch = [(max(abs(fdelta(f, base[v][f], solo[v][f])) for f in GF) if solo[v] and base[v] else 0, v) for v in vs]
                ch.sort(reverse=True); amt, k = ch[0]
                if amt < 0.15 or solo[k] is None or abs(solo[k]["level_db"] - base[k]["level_db"]) > LEVEL_TOL or n >= 3:
                    continue
                dd = sorted(GF, key=lambda f: -abs(fdelta(f, base[k][f], solo[k][f])))[:2]
                T.append({"seed": sd, "voice": k, "voices": vs, "base": {str(v): base[v] for v in vs}, "goal": {f: solo[k][f] for f in dd}}); n += 1
            print(sd, n, flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    Path(out).write_text(json.dumps(T))


def evaluate(model, test, out, data_p=None, K=4):
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    if model not in ("rand", "bdir"):
        meta = json.loads(Path(model, "meta.json").read_text()); voc = PVocab.frm(meta["vocab"])
        net = Net5(voc, T=meta.get("T", 8), arch=meta["arch"]); sd = torch.load(Path(model) / "net.pt")
        if "gru.weight_ih" in sd:  # models saved before the ModuleList change (REC-5): mf.X -> mf.0.X etc.
            sd = {(k.replace("mf.", "mf.0.", 1) if k.startswith("mf.") else k.replace("mb.", "mb.0.", 1) if k.startswith("mb.") else
                   k.replace("gru.", "gru.0.", 1) if k.startswith("gru.") else k): v for k, v in sd.items()}
        net.load_state_dict(sd); net.eval()
    if model == "bdir":
        from rec2 import bdir_table
        tab = bdir_table(json.loads(l) for l in [])  # placeholder (not used)
        acc = {}
        for r in load5(data_p):
            if VAL[0] <= r["seed"] < VAL[1]:
                continue
            for e in r["edits"]:
                c = r["ctrls"][e["ctrl"]]; mp = r["graph"]["nodes"][c[0]]["module"] + "." + c[1]
                for v in r["voices"]:
                    s, b = e["solo"][str(v)], r["base"][str(v)]
                    if s is None:
                        continue
                    acc.setdefault((mp, e["bin"]), []).append([fdelta(f, b[f], s[f]) for f in GF])
        tab = {k: np.mean(v, 0) for k, v in acc.items()}
    rr = random.Random(0); items = []
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="rec5e-")
        try:
            w, g, ctrls = PL.make_work(sd, d); vs = voices(g)
            cs = [i for i, c in enumerate(ctrls) if c[0] != "vmix"]
            ops_list, idx = [], []
            for ti, t in enumerate(ts):
                k = t["voice"]; b = t["base"][str(k)]
                if model == "rand":
                    cand = [(rr.choice(cs), rr.choice(BINS)) for _ in range(K)]
                elif model == "bdir":
                    need = {f: fdelta(f, b[f], t["goal"][f]) for f in t["goal"]}; sc = []
                    for ci in cs:
                        c = ctrls[ci]; mp = g["nodes"].get(c[0], {}).get("module", "") + "." + c[1]
                        for bb in BINS:
                            v = tab.get((mp, bb))
                            if v is not None:
                                sc.append((sum(abs(v[GF.index(f)] - need[f]) for f in need), ci, bb))
                    sc.sort(); cand = [(ci, bb) for _, ci, bb in sc[:K]]
                else:
                    with torch.no_grad():
                        o = net(encode5(g, ctrls, voc, k), obs5(b, t["goal"]))
                    o[[i for i in range(len(ctrls)) if i not in cs]] = -1e9
                    cand = [(i // len(BINS), BINS[i % len(BINS)]) for i in torch.topk(o.reshape(-1), K).indices.tolist()]
                for r_, (ci, bb) in enumerate(cand):
                    c = ctrls[ci]; op = {"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, bb), 6)}
                    for v in vs:
                        ops_list.append(solo_ops(g, v, [op])); idx.append((ti, r_, v))
            S = D.render_many(w, ops_list); got = {}
            for (ti, r_, v), s in zip(idx, S):
                got.setdefault((ti, r_), {})[v] = s
            for ti, t in enumerate(ts):
                k = t["voice"]; others = [v for v in vs if v != k]; res = []
                for r_ in range(K):
                    sol = got.get((ti, r_), {})
                    res.append(ok5(sol.get(k), t["base"][str(k)], t["goal"], [sol.get(v) for v in others], [t["base"][str(v)] for v in others]))
                items.append({"seed": sd, "i": ti, "top1": bool(res[0]), "topk": bool(any(res))})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "top1": sum(x["top1"] for x in items), "topK": sum(x["topk"] for x in items), "K": K, "items": items}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(rep))
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b", nargs="?"); ap.add_argument("c", nargs="?")
    ap.add_argument("--arch", default="PORT"); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--T", type=int, default=8); ap.add_argument("--data"); ap.add_argument("--K", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "data":
        data(a.a, int(a.b), int(a.c))
    elif a.cmd == "train":
        train(a.a, a.b, a.arch, a.epochs, T=a.T)
    elif a.cmd == "maketest":
        maketest(a.a, int(a.b), int(a.c))
    elif a.cmd == "maketest-mod":
        maketest(a.a, int(a.b), int(a.c), seed=44, only_mod=True)
    elif a.cmd == "eval":
        evaluate(a.a, a.b, a.c, a.data, a.K)
