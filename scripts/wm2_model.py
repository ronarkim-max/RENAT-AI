"""WM-2 cross-work graph world model (RENAT-native weights). See research/genesis/world-2026-12-13/PREREG-WM2.md.

  python3 scripts/wm2_model.py train <wm2.jsonl> <out_dir> [split_seed=1480] [epochs=300]
  python3 scripts/wm2_model.py eval  <wm2.jsonl> <out_dir> [split_seed=1480]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATS = ["level_db", "level_range_db", "bright_hz", "events_per_s", "lr_corr", "level_slope_db", "bright_slope_oct"]
MODULES = ["oscillator", "noise", "map_range", "filter", "to_audio", "math", "mix", "audio_out", "shaper", "chance", "envelope",
           "delay", "place", "slew"]
ENUMS = {"shape": ["sine", "triangle", "saw", "square"], "kind": ["smooth", "white"],
         "type": ["lowpass", "highpass", "bandpass", "notch", "peak", "lowshelf", "highshelf"],
         "mode": ["soft", "hard", "fold"], "op": ["add", "sub", "mul", "div", "min", "max", "pow"]}
LOGP = {"freq", "rate", "rate_hz", "delay_s", "attack_s", "decay_s", "release_s", "length_s", "q", "drive", "time_s", "room_w", "room_d",
        "room_h", "glide_s", "min_gap_s"}
NUMP = ["freq", "amp", "offset", "rate", "q", "gain_db", "drive", "level", "delay_s", "feedback", "mix", "in_min", "in_max", "out_min",
        "out_max", "curve", "attack_s", "decay_s", "sustain", "release_s", "rate_hz", "probability", "length_s", "x", "y", "z",
        "room_w", "room_d", "room_h", "absorb", "tail", "gain", "time_s"] + [f"g{i}" for i in range(1, 9)]
PORTS = ["in", "cutoff_mod", "freq_mod", "phase_mod", "a", "b", "gate", "clock", "x", "y", "z", "left", "right", "time_mod"] + [f"in{i}" for i in range(1, 9)]
SRCP = ["out", "gate", "value", "left", "right"]


def enc_param(k, v):
    if k in LOGP:
        return math.log(max(float(v), 1e-4))
    return float(v)


def node_vec(n):
    m = np.zeros(len(MODULES)); m[MODULES.index(n["module"])] = 1 if n["module"] in MODULES else 0
    p = np.zeros(len(NUMP)); mask = np.zeros(len(NUMP))
    for i, k in enumerate(NUMP):
        if k in n["params"] and isinstance(n["params"][k], (int, float)) and not isinstance(n["params"][k], bool):
            p[i] = enc_param(k, n["params"][k]); mask[i] = 1
    e = []
    for k, ch in ENUMS.items():
        oh = np.zeros(len(ch))
        if k in n["params"] and n["params"][k] in ch:
            oh[ch.index(n["params"][k])] = 1
        e.append(oh)
    dom = [1.0 if n.get("domain") == "audio" else 0.0]
    return np.concatenate([m, p, mask, *e, dom])


def graph_tensors(g, ops=()):
    nodes = {k: {"module": v["module"], "params": dict(v["params"]), "domain": v.get("domain")} for k, v in g["nodes"].items()}
    for op in ops:
        if op["node"] in nodes:
            nodes[op["node"]]["params"][op["param"]] = op["value"]
    ids = sorted(nodes)
    ix = {k: i for i, k in enumerate(ids)}
    X = np.stack([node_vec(nodes[k]) for k in ids])
    E = [(ix[a], ix[b], PORTS.index(bp) if bp in PORTS else 0, SRCP.index(ap) if ap in SRCP else 0) for a, ap, b, bp in g["edges"] if a in ix and b in ix]
    out = ix.get("spk", len(ids) - 1)
    return X, np.array(E, dtype=np.int64).reshape(-1, 4), out


def bag_vec(g, ops=()):
    X, E, _ = graph_tensors(g, ops)
    return np.concatenate([X.sum(0), X.max(0), X.min(0), [len(X), len(E)]])


class GNN(nn.Module):
    def __init__(self, din, h=96, rounds=4, nout=len(FEATS)):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Linear(h, h))
        self.port = nn.Embedding(len(PORTS), h)
        self.srcp = nn.Embedding(len(SRCP), h)
        self.msg = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, h))
        self.back = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, h))  # downstream context (reverse edges)
        self.upd = nn.GRUCell(2 * h, h)
        self.rounds = rounds
        self.att = nn.Linear(h, 1)
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, nout))
        self.node_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, len(NODE_FEATS)))  # WM-2b dense supervision

    def forward(self, X, E, out_idx, batch, nb, nodes=False):
        hN = self.inp(X)
        src, dst, port, sp = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
        et = self.port(port) + self.srcp(sp)
        for _ in range(self.rounds):
            m = self.msg(torch.cat([hN[src], et], 1))
            agg = torch.zeros_like(hN).index_add_(0, dst, m)
            mb = self.back(torch.cat([hN[dst], et], 1))
            aggb = torch.zeros_like(hN).index_add_(0, src, mb)
            hN = self.upd(torch.cat([agg, aggb], 1), hN)
        a = self.att(hN).squeeze(1)
        a = torch.exp(a - a.max())
        den = torch.zeros(nb).index_add_(0, batch, a) + 1e-9
        pooled = torch.zeros(nb, hN.shape[1]).index_add_(0, batch, hN * a[:, None]) / den[:, None]
        y = self.head(torch.cat([pooled, hN[out_idx]], 1))
        return (y, self.node_head(hN)) if nodes else y


def load(path):
    rows = []
    for l in open(path):
        r = json.loads(l)
        if not r.get("ok"):
            continue
        rs = [x for x in r["renders"] if "sound" in x]
        if not rs or rs[0]["ops"]:
            continue
        rows.append(r)
    return rows


def label(sound):
    """Model space: level clipped at -80 dB (silent works otherwise give -240 outliers), brightness in octaves (log2 Hz)."""
    y = [sound[f] for f in FEATS]
    y[FEATS.index("level_db")] = max(y[FEATS.index("level_db")], -80.0)
    y[FEATS.index("bright_hz")] = math.log2(max(y[FEATS.index("bright_hz")], 20.0))
    return np.array(y, dtype=np.float32)


def unlabel(y):
    y = np.array(y, dtype=np.float64).copy()
    y[..., FEATS.index("bright_hz")] = 2.0 ** y[..., FEATS.index("bright_hz")]
    return y


NODE_FEATS = ["rms_db", "log_cross", "has_pitch", "log_pitch", "mean"]


def node_targets(g, node_feats):
    """Per-node targets in graph_tensors' node order (sorted ids); main output port = '.out' else the first port."""
    ids = sorted(g["nodes"])
    T = np.zeros((len(ids), len(NODE_FEATS)), dtype=np.float32); M = np.zeros(len(ids), dtype=np.float32)
    if not node_feats:
        return T, M
    for i, nid in enumerate(ids):
        k = f"{nid}.out" if f"{nid}.out" in node_feats else next((x for x in node_feats if x.startswith(nid + ".")), None)
        if k is None:
            continue
        f = node_feats[k]
        T[i] = [max(f["rms_db"], -80.0) / 20.0, math.log1p(max(f["crossings_hz"], 0.0)), 1.0 if f["pitch_hz"] else 0.0,
                math.log2(f["pitch_hz"]) - 8 if f["pitch_hz"] else 0.0, max(min(f["mean"], 5.0), -5.0)]
        M[i] = 1.0
    return T, M


def samples(rows):
    S = []
    for r in rows:
        for x in r["renders"]:
            if "sound" in x:
                S.append((r["seed"], r["graph"], x["ops"], label(x["sound"]), x.get("nodes")))
    return S


def collate(items, norm):
    Xs, Es, outs, bat = [], [], [], []
    off = 0
    for b, (_, g, ops, *_) in enumerate(items):
        X, E, o = graph_tensors(g, ops)
        Xs.append((X - norm["xm"]) / norm["xs"]); E = E.copy(); E[:, :2] += off; Es.append(E); outs.append(o + off); bat += [b] * len(X); off += len(X)
    return (torch.tensor(np.concatenate(Xs), dtype=torch.float32), torch.tensor(np.concatenate(Es)), torch.tensor(outs),
            torch.tensor(bat), len(items))


def split(rows, cut):
    return [r for r in rows if r["seed"] < cut], [r for r in rows if r["seed"] >= cut]


def train(path, out, cut=1480, epochs=300, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, te = split(load(path), cut)
    S = samples(tr)
    Xall = np.concatenate([graph_tensors(g, ops)[0] for _, g, ops, *_ in S[:2000]])
    Y = np.stack([s[3] for s in S])
    norm = {"xm": Xall.mean(0), "xs": Xall.std(0) + 1e-6, "ym": Y.mean(0), "ys": Y.std(0) + 1e-6}
    model = GNN(Xall.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ym, ys = torch.tensor(norm["ym"]), torch.tensor(norm["ys"])
    # pre-collate batches once (CPU)
    # batches are whole works (base + its edits) so an auxiliary loss can target the causal deltas f(G')-f(G) directly
    works = {}
    for i, sm in enumerate(S):
        works.setdefault(sm[0], []).append(i)
    wk = list(works)
    bw = 16
    for ep in range(epochs):
        perm = np.random.permutation(len(wk))
        tot = 0.0
        model.train()
        for i in range(0, len(wk), bw):
            idx = [j for w_ in perm[i:i + bw] for j in works[wk[w_]]]
            items = [S[j] for j in idx]
            X, E, o, b, nb = collate(items, norm)
            y = (torch.tensor(np.stack([it[3] for it in items])) - ym) / ys
            if NODE_W > 0:
                p, pn = model(X, E, o, b, nb, nodes=True)
                TM = [node_targets(it[1], it[4] if len(it) > 4 else None) for it in items]
                Tn = torch.tensor(np.concatenate([t for t, _ in TM])); Mn = torch.tensor(np.concatenate([m_ for _, m_ in TM]))
                nl = (nn.functional.smooth_l1_loss(pn, Tn, reduction="none").mean(1) * Mn).sum() / (Mn.sum() + 1e-6)
            else:
                p = model(X, E, o, b, nb); nl = 0.0
            loss = nn.functional.smooth_l1_loss(p, y) + NODE_W * nl
            base_pos = {}
            for k_, it in enumerate(items):
                if not it[2]:
                    base_pos[it[0]] = k_
            pa = [k_ for k_, it in enumerate(items) if it[2] and it[0] in base_pos]
            if pa:
                pb_ = [base_pos[items[k_][0]] for k_ in pa]
                loss = loss + DELTA_W * nn.functional.smooth_l1_loss(p[pa] - p[pb_], y[pa] - y[pb_])
                if SIGN_W > 0:  # WM-2c: direction of each causal delta as a classification target (logistic on sign)
                    dy = y[pa] - y[pb_]; dp = p[pa] - p[pb_]
                    m_ = (dy.abs() > 0.05).float()
                    loss = loss + SIGN_W * (nn.functional.softplus(-torch.sign(dy) * dp * 4.0) * m_).sum() / (m_.sum() + 1e-6)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(items)
        sched.step()
        if ep % 20 == 0 or ep == epochs - 1:
            print(json.dumps({"epoch": ep, "loss": round(tot / len(S), 4)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "norm": {k: v.tolist() for k, v in norm.items()}, "din": Xall.shape[1]}, Path(out) / "gnn.pt")


def load_model(out):
    ck = torch.load(Path(out) / "gnn.pt", weights_only=False)
    m = GNN(ck["din"]); m.load_state_dict(ck["state"], strict=False); m.eval()  # pre-WM-2b checkpoints have no node head
    norm = {k: np.array(v, dtype=np.float32) for k, v in ck["norm"].items()}
    return m, norm


@torch.no_grad()
def predict(m, norm, items):
    P = []
    for i in range(0, len(items), 256):
        X, E, o, b, nb = collate(items[i:i + 256], norm)
        P.append(m(X, E, o, b, nb).numpy() * norm["ys"] + norm["ym"])
    return np.concatenate(P)


SIGN_W = 0.0  # WM-2c: weight of the delta-direction loss
NODE_W = 0.0  # WM-2b: weight of the per-node dense-supervision loss (0 = WM-2 model)
DELTA_W = 2.0  # weight of the causal-delta loss (prereg: model G)
THR = {"level_db": 0.5, "level_range_db": 0.3, "bright_hz": 0.05, "events_per_s": 0.1, "lr_corr": 0.005, "level_slope_db": 0.3, "bright_slope_oct": 0.05}


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def delta_stats(pd, yd):
    out = {}
    for k, f in enumerate(FEATS):
        big = np.abs(yd[:, k]) > THR[f]
        r = float(np.corrcoef(pd[:, k], yd[:, k])[0, 1]) if yd[:, k].std() > 0 and pd[:, k].std() > 0 else 0.0
        sign = float(np.mean(np.sign(pd[big, k]) == np.sign(yd[big, k]))) if big.any() else None
        out[f] = {"r": round(r, 3), "sign_acc": sign and round(sign, 3), "n_big": int(big.sum())}
    return out


def evaluate(path, out, cut=1480):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, te = split(load(path), cut)
    Str, Ste = samples(tr), samples(te)
    ytr, yte = np.stack([s[3] for s in Str]), np.stack([s[3] for s in Ste])
    m, norm = load_model(out)
    preds = {"gnn": predict(m, norm, Ste)}
    Btr, Bte = np.stack([bag_vec(g, ops) for _, g, ops, *_ in Str]), np.stack([bag_vec(g, ops) for _, g, ops, *_ in Ste])
    mu, sd = ytr.mean(0), ytr.std(0) + 1e-9
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=0).fit(Btr, (ytr - mu) / sd)
    preds["bag_extratrees"] = et.predict(Bte) * sd + mu
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, max_iter=600, random_state=0)).fit(Btr, (ytr - mu) / sd)
    preds["bag_mlp"] = mlp.predict(Bte) * sd + mu
    preds["mean"] = np.tile(mu, (len(Ste), 1))
    # edit deltas: pairs (base, edited) within a test work
    base_ix = {}
    for i, (seed, _, ops, *_) in enumerate(Ste):
        if not ops:
            base_ix[seed] = i
    pairs = [(base_ix[s[0]], i) for i, s in enumerate(Ste) if s[2] and s[0] in base_ix]
    res = {"n_train_works": len(tr), "n_test_works": len(te), "n_test_samples": len(Ste), "n_test_edits": len(pairs), "models": {}}
    yd = np.stack([yte[j] - yte[i] for i, j in pairs])
    for k, p in preds.items():
        pdl = np.stack([p[j] - p[i] for i, j in pairs])
        res["models"][k] = {"abs_r2": {f: round(float(v), 3) for f, v in zip(FEATS, r2(p, yte))}, "delta": delta_stats(pdl, yd)}
    Path(out, "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, path, out = sys.argv[1:4]
    cut = int(sys.argv[4]) if len(sys.argv) > 4 else 1480
    if cmd == "train":
        train(path, out, cut, int(sys.argv[5]) if len(sys.argv) > 5 else 300)
    else:
        evaluate(path, out, cut)
