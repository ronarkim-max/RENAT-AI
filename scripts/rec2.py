"""REC-2: goal-conditioned single-parameter edits ("make it sound like THAT"), trained with hindsight goals (HER) from
rec_data rows. Input = work graph + base observation + goal (2 target features). See research/genesis/rec-2026-12-14.

  PYTHONPATH=. python3 scripts/rec2.py maketest <holdout_test_dir> <out.json>          # hidden goals on holdout works
  PYTHONPATH=. python3 scripts/rec2.py train <data.jsonl>[,more] <out_dir> --arch R|F [--epochs 20]
  PYTHONPATH=. python3 scripts/rec2.py eval <model_dir|bdir|rand> <test.json> <out.json> [--K 4] [--data ...]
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
from rec_model import BINS, Vocab, encode, sv  # noqa: E402

GF = ["bright_hz", "level_range_db", "lr_corr", "events_per_s"]
TOL = {"bright_hz": ("rel", 0.12), "level_range_db": ("abs", 1.0), "lr_corr": ("abs", 0.05), "events_per_s": ("rel", 0.20)}
LEVEL_TOL = 2.0
VAL = (9500, 9600)


def fdelta(f, a, b):  # normalised change from a to b
    if f in ("bright_hz", "events_per_s"):
        return math.log2(max(1e-3, b + 1e-3) / max(1e-3, a + 1e-3))
    if f == "level_range_db":
        return (b - a) / 3.0
    return (b - a) * 10.0


def ok_goal(s, base, goal):
    if s is None or abs(s["level_db"] - base["level_db"]) > LEVEL_TOL:
        return False
    for f, tgt in goal.items():
        kind, t = TOL[f]
        if kind == "rel":
            if abs(s[f] - tgt) > t * max(abs(tgt), 1e-3):
                return False
        elif abs(s[f] - tgt) > t:
            return False
    return True


def pick_goal(base, s, rng):
    """2 goal features: those the edit moved most (normalised), so the goal is a real change."""
    d = sorted(GF, key=lambda f: -abs(fdelta(f, base[f], s[f])))
    return {f: s[f] for f in d[:2]}


def obs_vec(base, goal):
    v = [sv(base[f]) for f in GF] + [sv(base["level_db"])]
    g = [fdelta(f, base[f], goal[f]) if f in goal else 0.0 for f in GF] + [1.0 if f in goal else 0.0 for f in GF]
    return torch.tensor(v + g, dtype=torch.float32)


class GNet(nn.Module):
    def __init__(self, voc, hid=128, T=8, arch="R"):
        super().__init__()
        self.T, self.arch = T, arch
        self.em = nn.Embedding(len(voc.mod) + 1, hid); self.ed = nn.Embedding(len(voc.dom) + 1, hid)
        self.ep = nn.Embedding(len(voc.par) + 1, hid); self.pv = nn.Linear(1, hid)
        self.ob = nn.Sequential(nn.Linear(13, hid), nn.GELU(), nn.Linear(hid, hid))
        nb = 1 if arch in ("R", "NE", "LOCAL") else T
        self.mf = nn.ModuleList([nn.Linear(hid, hid) for _ in range(nb)]); self.mb = nn.ModuleList([nn.Linear(hid, hid) for _ in range(nb)])
        self.gru = nn.ModuleList([nn.GRUCell(4 * hid, hid) for _ in range(nb)])
        self.head = nn.Sequential(nn.Linear(4 * hid + 4, 2 * hid), nn.GELU(), nn.Linear(2 * hid, len(BINS)))

    def forward(self, s, o, all_steps=False):
        if self.arch in ("NE", "LOCAL"):  # ablations: graph connections removed (and for LOCAL also no global pooling)
            s = dict(s); s["src"] = s["src"][:0]; s["dst"] = s["dst"][:0]
        x = self.em(s["mod"]) + self.ed(s["dom"])
        if len(s["pn"]):
            x = x.index_add(0, s["pi"], self.ep(s["pn"]) * torch.tanh(self.pv(s["pv"][:, None])))
        gv = self.ob(o)[None]
        go = gv.expand(x.shape[0], -1)
        h, outs = x, []
        for t in range(self.T):
            k = 0 if self.arch in ("R", "NE", "LOCAL") else t
            z = torch.zeros_like(h)
            mf = z.index_add(0, s["dst"], self.mf[k](h[s["src"]])) if len(s["src"]) else z
            mb = z.index_add(0, s["src"], self.mb[k](h[s["dst"]])) if len(s["src"]) else z
            pool = torch.zeros_like(h) if self.arch == "LOCAL" else h.mean(0, keepdim=True).expand_as(h)
            h = self.gru[k](torch.cat([mf + mb, x, pool, go], 1), h)
            if all_steps or t == self.T - 1:
                gp = torch.zeros(len(s["cn"]), h.shape[1]) if self.arch == "LOCAL" else h.mean(0, keepdim=True).expand(len(s["cn"]), -1)
                hc = torch.cat([h[s["cn"]], self.ep(s["cp"]), gv.expand(len(s["cn"]), -1), gp, s["cf"]], 1)
                outs.append(self.head(hc))
        return outs if all_steps else outs[-1]


def load(paths):
    rows, seen = [], set()
    for p in paths.split(","):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r["seed"] not in seen and r["ctrls"] and r["edits"]:
                    seen.add(r["seed"]); rows.append(r)
    return rows


def episodes(r, rng, per=8):
    """HER: goals = achieved features of random edits of this work; label every observed edit that also reaches it."""
    E = [e for e in r["edits"] if abs(e["sound"]["level_db"] - r["base"]["level_db"]) <= LEVEL_TOL]
    out = []
    for e in rng.sample(E, min(per, len(E))):
        goal = pick_goal(r["base"], e["sound"], rng)
        y = torch.zeros(len(r["ctrls"]), len(BINS)); m = torch.zeros(len(r["ctrls"]), len(BINS))
        for e2 in r["edits"]:
            bi = BINS.index(e2["bin"]); m[e2["ctrl"], bi] = 1
            y[e2["ctrl"], bi] = float(ok_goal(e2["sound"], r["base"], goal))
        out.append((obs_vec(r["base"], goal), y, m))
    return out


def train(data, out, arch="R", epochs=20, hid=128, T=8, seed=0):
    torch.manual_seed(seed); random.seed(seed); torch.set_num_threads(int(__import__("os").environ.get("REC_THREADS", "2")))
    rows = load(data); voc = Vocab()
    for r in rows:
        voc.add(r["graph"], r["ctrls"])
    tr = [r for r in rows if not (VAL[0] <= r["seed"] < VAL[1])]; va = [r for r in rows if VAL[0] <= r["seed"] < VAL[1]]
    enc = {r["seed"]: encode(r["graph"], r["ctrls"], voc) for r in rows}
    rngv = random.Random(1); vep = {r["seed"]: episodes(r, rngv, 4) for r in va}
    net = GNet(voc, hid, T, arch); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    log, best, t0 = [], -1.0, time.time(); Path(out).mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for ep in range(epochs):
        net.train(); rng.shuffle(tr); tl = 0.0
        for r in tr:
            s = enc[r["seed"]]
            for o, y, m in episodes(r, rng, 4):
                outs = net(s, o, all_steps=True); loss = 0.0
                for k, lo in enumerate(outs):
                    l = nn.functional.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(10.0), reduction="none")
                    loss = loss + (k + 1) / len(outs) * (l * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += float(loss)
        net.eval(); hit = n = 0
        with torch.no_grad():
            for r in va:
                for o, y, m in vep[r["seed"]]:
                    if y.sum() == 0:
                        continue
                    sc = net(enc[r["seed"]], o).masked_fill(m == 0, -1e9); hit += float(y.view(-1)[int(sc.argmax())]); n += 1
        acc = round(hit / max(1, n), 4)
        log.append({"epoch": ep, "loss": round(tl / max(1, len(tr)), 4), "val_top1_hit": acc, "s": round(time.time() - t0, 1)}); print(json.dumps(log[-1]), flush=True)
        if acc > best:
            best = acc; torch.save(net.state_dict(), Path(out) / "net.pt")
    Path(out, "meta.json").write_text(json.dumps({"arch": arch, "hid": hid, "T": T, "vocab": voc.to(), "params": sum(p.numel() for p in net.parameters()),
                                                   "log": log, "best_val": best, "n_train": len(tr), "data": data}))


def maketest(test_dir, out, seed=21):
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    key = json.load(open(Path(test_dir) / "KEY.json")); rng = np.random.default_rng(seed); T = []
    for sd in key:
        d = tempfile.mkdtemp(prefix="rec2t-")
        try:
            w, g, ctrls = PL.make_work(int(sd), d)
            hidden = []
            while len(hidden) < 12:
                i = int(rng.integers(len(ctrls))); b = int(rng.choice(BINS)); c = ctrls[i]
                hidden.append([{"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, b), 6)}])
            S = D.render_many(w, [[]] + hidden); base = S[0]; n = 0
            for ops, s in zip(hidden, S[1:]):
                if s is None or abs(s["level_db"] - base["level_db"]) > LEVEL_TOL or n >= 6:
                    continue
                goal = pick_goal(base, s, None)
                if max(abs(fdelta(f, base[f], s[f])) for f in goal) < 0.15:  # trivial goal (no audible change): skip
                    continue
                T.append({"seed": int(sd), "base": base, "goal": goal}); n += 1
        finally:
            shutil.rmtree(d, ignore_errors=True)
        print(sd, n, flush=True)
    Path(out).write_text(json.dumps(T))  # hidden edits are NOT stored


def bdir_table(rows):
    """Average normalised effect of (module.param, bin) on each goal feature, and its level change, from training data."""
    acc = {}
    for r in rows:
        for e in r["edits"]:
            c = r["ctrls"][e["ctrl"]]; k = (r["graph"]["nodes"][c[0]]["module"] + "." + c[1], e["bin"])
            a = acc.setdefault(k, []); a.append([fdelta(f, r["base"][f], e["sound"][f]) for f in GF] + [e["sound"]["level_db"] - r["base"]["level_db"]])
    return {k: np.mean(np.array(v), 0) for k, v in acc.items()}


def evaluate(model, test, out, K=4, data=None):
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    if model == "bdir":
        tab = bdir_table([r for r in load(data) if not (VAL[0] <= r["seed"] < VAL[1])])
    elif model != "rand":
        meta = json.loads(Path(model, "meta.json").read_text()); voc = Vocab.frm(meta["vocab"])
        net = GNet(voc, meta["hid"], meta["T"], meta["arch"]); net.load_state_dict(torch.load(Path(model) / "net.pt")); net.eval()
    rr = random.Random(0); items = []; t_inf = 0.0
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="rec2e-")
        try:
            w, g, ctrls = PL.make_work(sd, d); ops_list, idx = [], []
            for ti, t in enumerate(ts):
                t0 = time.time()
                if model == "rand":
                    cand = [(rr.randrange(len(ctrls)), rr.choice(BINS)) for _ in range(K)]
                elif model == "bdir":
                    need = {f: fdelta(f, t["base"][f], t["goal"][f]) for f in t["goal"]}; sc = []
                    for ci, c in enumerate(ctrls):
                        mp = g["nodes"].get(c[0], {}).get("module", "") + "." + c[1]
                        for b in BINS:
                            v = tab.get((mp, b))
                            if v is None:
                                continue
                            err = sum(abs(v[GF.index(f)] - need[f]) for f in need) + 0.3 * max(0.0, abs(v[-1]) - LEVEL_TOL)
                            sc.append((err, ci, b))
                    sc.sort(); cand = [(ci, b) for _, ci, b in sc[:K]]
                else:
                    with torch.no_grad():
                        o = net(encode(g, ctrls, voc), obs_vec(t["base"], t["goal"])).reshape(-1)
                    cand = [(i // len(BINS), BINS[i % len(BINS)]) for i in torch.topk(o, min(K, len(o))).indices.tolist()]
                t_inf += time.time() - t0
                for r_, (ci, b) in enumerate(cand):
                    c = ctrls[ci]; ops_list.append([{"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, b), 6)}]); idx.append((ti, r_))
            S = D.render_many(w, ops_list); res = {}
            for (ti, r_), s in zip(idx, S):
                res.setdefault(ti, []).append(ok_goal(s, ts[ti]["base"], ts[ti]["goal"]))
            for ti in range(len(ts)):
                items.append({"seed": sd, "i": ti, "top1": bool(res[ti][0]), "topk": bool(any(res[ti]))})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "top1": sum(x["top1"] for x in items), "topK": sum(x["topk"] for x in items), "K": K, "infer_s": round(t_inf, 3), "items": items}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(rep))
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__" and sys.argv[1] not in ("loop", "llmtasks", "llmscore", "et", "hybrid", "maketest-cont"):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("c", nargs="?")
    ap.add_argument("--arch", default="R"); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--data", default="var/rec-all.jsonl"); a = ap.parse_args()
    if a.cmd == "maketest":
        maketest(a.a, a.b)
    elif a.cmd == "train":
        train(a.a, a.b, a.arch, a.epochs)
    elif a.cmd == "eval":
        evaluate(a.a, a.b, a.c, a.K, a.data)


def closed_loop(model, test, out, steps=3):
    """REC-3 (system): propose -> render -> observe -> re-propose from the observed state (graph params updated with
    the applied edit), up to `steps` renders; vs open-loop top-`steps` at the same render budget (evaluate() --K)."""
    import copy
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    meta = json.loads(Path(model, "meta.json").read_text()); voc = Vocab.frm(meta["vocab"])
    net = GNet(voc, meta["hid"], meta["T"], meta["arch"]); net.load_state_dict(torch.load(Path(model) / "net.pt")); net.eval()
    items = []
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="rec3-")
        try:
            w, g0, c0 = PL.make_work(sd, d)
            for ti, t in enumerate(ts):
                g, ctrls, obs, ops, hist, okk, tried = copy.deepcopy(g0), [list(c) for c in c0], dict(t["base"]), [], [], False, set()
                for st in range(steps):
                    with torch.no_grad():
                        o = net(encode(g, ctrls, voc), obs_vec(obs, t["goal"])).reshape(-1)
                    order = torch.argsort(o, descending=True).tolist()
                    i = next(i for i in order if (i // len(BINS), BINS[i % len(BINS)]) not in tried)
                    ci, b = i // len(BINS), BINS[i % len(BINS)]; tried.add((ci, b))
                    c = ctrls[ci]; v = round(edit_value(tuple(c), b), 6)
                    cand = [x for x in ops if not (x["node"] == c[0] and x["param"] == c[1])] + [{"op": "setParam", "node": c[0], "param": c[1], "value": v}]
                    s = D.render_many(w, [cand])[0]
                    hist.append({"ops": cand, "ok": ok_goal(s, t["base"], t["goal"])})
                    if s is None:
                        continue
                    if ok_goal(s, t["base"], t["goal"]):
                        okk = True; break
                    # accept the move only if it got closer to the goal (observe -> critique -> revise)
                    dist = lambda x: sum(abs(fdelta(f, x[f], t["goal"][f])) for f in t["goal"]) + max(0.0, abs(x["level_db"] - t["base"]["level_db"]) - LEVEL_TOL)  # noqa: E731
                    if dist(s) < dist(obs):
                        ops, obs = cand, s
                        g["nodes"][c[0]]["params"][c[1]] = v; c[2] = v
                items.append({"seed": sd, "i": ti, "ok": okk, "renders": len(hist)})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "success": sum(x["ok"] for x in items), "mean_renders": round(sum(x["renders"] for x in items) / len(items), 2), "steps": steps, "items": items}
    Path(out).write_text(json.dumps(rep)); print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__" and sys.argv[1] == "loop":
    closed_loop(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3)


FEAT_TXT = {"bright_hz": ("brightness (spectral centroid)", "Hz"), "level_range_db": ("loudness movement over time (level range)", "dB"),
            "lr_corr": ("stereo correlation (1 = mono, lower = wider)", ""), "events_per_s": ("event density", "events/s")}


def make_llm_tasks(test, act_root, out_root):
    """The same REC-2 goals as obs-edit task dirs (Act digest + instruction with the measured state and the target)."""
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    for sd, ts in by.items():
        od = Path(out_root) / f"w{sd}"; od.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(act_root) / f"w{sd}" / "digest.txt", od / "digest.txt")
        lines = []
        for ti, t in enumerate(ts):
            parts = []
            for f, tgt in t["goal"].items():
                nm, u = FEAT_TXT[f]
                parts.append(f"{nm} from {t['base'][f]:.3g}{(' ' + u) if u else ''} to about {tgt:.3g}{(' ' + u) if u else ''}")
            ins = ("Measured now: loudness %.1f dB. Change " % t["base"]["level_db"]) + " and ".join(parts) + \
                  ", keeping overall loudness within 2 dB. Change exactly one parameter."
            lines.append(json.dumps({"id": f"{sd}:{ti}", "instruction": ins}))
        (od / "tasks.jsonl").write_text("\n".join(lines) + "\n")


def score_llm(test, tmpl):
    import wm2_data as D
    import wm2_plan as PL
    T = json.load(open(test)); by = {}
    for i, t in enumerate(T):
        by.setdefault(t["seed"], []).append(t)
    items = {}
    for sd, ts in by.items():
        f = Path(tmpl.replace("{seed}", str(sd)))
        if not f.exists():
            continue
        rows = {r["id"]: r for r in json.load(open(f))["rows"]}
        d = tempfile.mkdtemp(prefix="rec2l-")
        try:
            w, g, ctrls = PL.make_work(sd, d)
            ops_l, idx = [], []
            for ti, t in enumerate(ts):
                r = rows.get(f"{sd}:{ti}")
                if r and r.get("ops"):
                    ops_l.append(r["ops"][:1]); idx.append(ti)
                else:
                    items[f"{sd}:{ti}"] = False
            S = D.render_many(w, ops_l) if ops_l else []
            for ti, s in zip(idx, S):
                items[f"{sd}:{ti}"] = ok_goal(s, ts[ti]["base"], ts[ti]["goal"])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print(json.dumps({"n": len(items), "success": sum(items.values())}))
    return items


if __name__ == "__main__" and sys.argv[1] == "llmtasks":
    make_llm_tasks(sys.argv[2], sys.argv[3], sys.argv[4])
if __name__ == "__main__" and sys.argv[1] == "llmscore":
    it = score_llm(sys.argv[2], sys.argv[3]); Path(sys.argv[4]).write_text(json.dumps(it))


def et_baseline(data, test, out, K=4):
    """Strong supervised baseline (no graph): ExtraTrees on [module, param, ctrl values, bin, base obs, goal] from the same
    HER episodes; graph context only as degree/upstream-module/size summaries (as REC-1 B1)."""
    import wm2_data as D
    import wm2_plan as PL
    from sklearn.ensemble import ExtraTreesClassifier
    from rec_data import edit_value
    rows = [r for r in load(data) if not (VAL[0] <= r["seed"] < VAL[1])]
    voc = Vocab()
    for r in rows:
        voc.add(r["graph"], r["ctrls"])

    def cf(g, ctrls):
        di, do, up = {}, {}, {}
        for e in g["edges"]:
            do[e[0]] = do.get(e[0], 0) + 1; di[e[2]] = di.get(e[2], 0) + 1; up.setdefault(e[2], g["nodes"].get(e[0], {}).get("module", ""))
        F = []
        for c in ctrls:
            m = g["nodes"].get(c[0], {}).get("module", ""); rg = (c[4] - c[3]) or 1.0
            F.append([voc.mod.get(m, 0), voc.par.get(m + "." + c[1], 0), sv(c[2]), (c[2] - c[3]) / rg, di.get(c[0], 0), do.get(c[0], 0), voc.mod.get(up.get(c[0], ""), 0), len(g["nodes"])])
        return F
    X, Y = [], []; rng = random.Random(0)
    for r in rows:
        Fc = cf(r["graph"], r["ctrls"])
        for o, y, m in episodes(r, rng, 4):
            ov = o.tolist()
            for ci in range(len(r["ctrls"])):
                for bi in range(len(BINS)):
                    if m[ci, bi]:
                        X.append(Fc[ci] + [bi] + ov); Y.append(int(y[ci, bi]))
    et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=0, class_weight="balanced").fit(np.array(X), np.array(Y))
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    items = []
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="rec2et-")
        try:
            w, g, ctrls = PL.make_work(sd, d); Fc = cf(g, ctrls); ops_l, idx = [], []
            for ti, t in enumerate(ts):
                ov = obs_vec(t["base"], t["goal"]).tolist()
                Q = [(ci, bi) for ci in range(len(ctrls)) for bi in range(len(BINS))]
                p = et.predict_proba(np.array([Fc[ci] + [bi] + ov for ci, bi in Q]))[:, 1]
                for r_, j in enumerate(np.argsort(-p)[:K]):
                    ci, bi = Q[j]; c = ctrls[ci]
                    ops_l.append([{"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, BINS[bi]), 6)}]); idx.append((ti, r_))
            S = D.render_many(w, ops_l); res = {}
            for (ti, r_), s_ in zip(idx, S):
                res.setdefault(ti, []).append(ok_goal(s_, ts[ti]["base"], ts[ti]["goal"]))
            for ti in range(len(ts)):
                items.append({"seed": sd, "i": ti, "top1": bool(res[ti][0]), "topk": bool(any(res[ti]))})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "top1": sum(x["top1"] for x in items), "topK": sum(x["topk"] for x in items), "K": K, "items": items}
    Path(out).write_text(json.dumps(rep)); print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__" and sys.argv[1] == "et":
    et_baseline(sys.argv[2], sys.argv[3], sys.argv[4])


def hybrid(model, test, out, budget=24, gens=3):
    """HYB-1: the network chooses WHICH parameters (discrete structure), CMA-ES tunes their continuous values (render-in-the-loop),
    vs the same render budget spent on (a) network top-`budget` discrete candidates, (c) CMA over all parameters, (d) random."""
    import cma
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    meta = json.loads(Path(model, "meta.json").read_text()); voc = Vocab.frm(meta["vocab"])
    net = GNet(voc, meta["hid"], meta["T"], meta["arch"]); net.load_state_dict(torch.load(Path(model) / "net.pt")); net.eval()
    pop = budget // gens; rr = np.random.default_rng(5); items = []

    def dist(s, t):
        if s is None:
            return 99.0
        return sum(abs(fdelta(f, s[f], t["goal"][f])) for f in t["goal"]) + max(0.0, abs(s["level_db"] - t["base"]["level_db"]) - LEVEL_TOL)

    def to_val(c, u):  # u in [0,1]: log-position for positive params (x 1/4 .. x 4 around v0), linear otherwise
        nid, pid, v0, lo, hi = c
        if v0 > 0:
            return float(np.clip(v0 * 2.0 ** (4 * u - 2), lo, hi))
        return float(lo + u * (hi - lo))

    def cma_run(w, t, cs, g_=None):
        es = cma.CMAEvolutionStrategy([0.5] * len(cs), 0.3, {"bounds": [0, 1], "popsize": pop, "verbose": -9, "seed": int(rr.integers(1e6))})
        ok = False
        for _ in range(g_ or gens):
            X = es.ask()
            S = D.render_many(w, [[{"op": "setParam", "node": c[0], "param": c[1], "value": round(to_val(c, x[i]), 6)} for i, c in enumerate(cs)] for x in X])
            L = [dist(s, t) for s in S]; ok = ok or any(ok_goal(s, t["base"], t["goal"]) for s in S); es.tell(X, L)
            if ok:
                break
        return ok
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="hyb-")
        try:
            w, g, ctrls = PL.make_work(sd, d)
            for ti, t in enumerate(ts):
                with torch.no_grad():
                    o = net(encode(g, ctrls, voc), obs_vec(t["base"], t["goal"]))  # [ctrl, bin]
                flat = torch.argsort(o.reshape(-1), descending=True).tolist()
                # (a) network discrete top-budget
                cand = [(i // len(BINS), BINS[i % len(BINS)]) for i in flat[:budget]]
                S = D.render_many(w, [[{"op": "setParam", "node": ctrls[ci][0], "param": ctrls[ci][1], "value": round(edit_value(ctrls[ci], b), 6)}] for ci, b in cand])
                a_ok = any(ok_goal(s, t["base"], t["goal"]) for s in S); S_a = S
                # (b) network picks 2 parameters (best-scoring distinct ctrls), CMA tunes them jointly
                pick = []
                for i in flat:
                    if i // len(BINS) not in pick:
                        pick.append(i // len(BINS))
                    if len(pick) == 2:
                        break
                b_ok = cma_run(w, t, [ctrls[i] for i in pick])
                # (c) CMA over all parameters
                c_ok = cma_run(w, t, ctrls)
                # (d) random single edits
                rc = [(int(rr.integers(len(ctrls))), int(rr.choice(BINS))) for _ in range(budget)]
                S = D.render_many(w, [[{"op": "setParam", "node": ctrls[ci][0], "param": ctrls[ci][1], "value": round(edit_value(ctrls[ci], b), 6)}] for ci, b in rc])
                d_ok = any(ok_goal(s, t["base"], t["goal"]) for s in S)
                # (e) adaptive split (HYB-2): network top-`pop` discrete first; only if unsolved, CMA on the 2 picked params for the rest
                e_ok = any(ok_goal(s, t["base"], t["goal"]) for s in S_a[:pop]) or cma_run(w, t, [ctrls[i] for i in pick], gens - 1)
                items.append({"seed": sd, "i": ti, "net_discrete": a_ok, "net_plus_cma": b_ok, "cma_all": c_ok, "random": d_ok, "adaptive": e_ok})
                print(sd, ti, items[-1], flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "budget": budget, **{k: sum(x[k] for x in items) for k in ("net_discrete", "net_plus_cma", "cma_all", "random", "adaptive")}, "items": items}
    Path(out).write_text(json.dumps(rep)); print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__" and sys.argv[1] == "hybrid":
    hybrid(sys.argv[2], sys.argv[3], sys.argv[4])


def maketest_cont(test_dir, out, seed=61):
    from rec_data import FRAC
    """HYB-2 goals: hidden edits of TWO parameters jointly, at continuous OFF-GRID values (positive params: x2^b with
    b ~ U(-2,2) and |b - nearest bin/0| >= 0.25; zero params: absolute position U(0.02, 0.98) away from FRAC points).
    Neither a single edit nor the discrete grid contains the exact answer. Hidden edits are not stored."""
    import wm2_data as D
    import wm2_plan as PL
    key = json.load(open(Path(test_dir) / "KEY.json")); rng = np.random.default_rng(seed); T = []

    def offgrid(c):
        nid, pid, v0, lo, hi = c
        while True:
            if v0 > 0:
                b = float(rng.uniform(-2, 2))
                if min(abs(b - g) for g in BINS + [0]) >= 0.25:
                    return float(np.clip(v0 * 2.0 ** b, lo, hi))
            else:
                u = float(rng.uniform(0.02, 0.98))
                if min(abs(u - g) for g in FRAC.values()) >= 0.08:
                    return float(lo + u * (hi - lo))
    for sd in key:
        d = tempfile.mkdtemp(prefix="hyb2t-")
        try:
            w, g, ctrls = PL.make_work(int(sd), d)
            hidden = []
            while len(hidden) < 14:
                i, j = rng.choice(len(ctrls), 2, replace=False)
                hidden.append([{"op": "setParam", "node": ctrls[k][0], "param": ctrls[k][1], "value": round(offgrid(ctrls[k]), 6)} for k in (int(i), int(j))])
            S = D.render_many(w, [[]] + hidden); base = S[0]; n = 0
            for ops, s in zip(hidden, S[1:]):
                if s is None or abs(s["level_db"] - base["level_db"]) > LEVEL_TOL or n >= 6:
                    continue
                goal = pick_goal(base, s, None)
                if max(abs(fdelta(f, base[f], s[f])) for f in goal) < 0.15:
                    continue
                T.append({"seed": int(sd), "base": base, "goal": goal}); n += 1
        finally:
            shutil.rmtree(d, ignore_errors=True)
        print(sd, n, flush=True)
    Path(out).write_text(json.dumps(T))


if __name__ == "__main__" and sys.argv[1] == "maketest-cont":
    maketest_cont(sys.argv[2], sys.argv[3])
