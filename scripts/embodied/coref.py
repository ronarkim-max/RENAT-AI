"""EMB-A2: binding speech, pointing, pinch, scene layout, sound features and edit history into one edit intent.
Replay fixtures only (no microphone, camera or model download): timestamped Korean transcript tokens + a 60 Hz pointer
trajectory + pinch span, over real REC-5 works (3-6 voices with measured level/brightness/pitch) laid out as objects.
Output: (target voice, attribute, direction, magnitude). Mapping an intent to concrete parameter ops stays with the
existing edit models / Table tools (not re-learned here).
  python3 scripts/embodied/coref.py make <out.jsonl> <seed> <n> [--test]
  python3 scripts/embodied/coref.py rules <fixtures.jsonl>
  python3 scripts/embodied/coref.py train <out_dir> <train.jsonl>
  python3 scripts/embodied/coref.py eval <model_dir> <fixtures.jsonl> <out.json>
Arms: R = deterministic late fusion (keyword rules + nearest object at the deictic word's time);
      L = learned joint model over words, gesture samples and object candidates;
      H = L with the rule cascade's per-candidate evidence fed in as features (algorithm inside the representation).
"""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ATTR = ["bright", "level", "pitch", "length", "speed"]
# phrase banks: train and test use disjoint surface forms for the same meaning (paraphrase generalisation)
LEX = {
    "train": {
        "bright": (["밝게", "더 밝게", "환하게"], ["어둡게", "더 어둡게", "탁하게"]),
        "level": (["크게", "더 크게", "키워"], ["작게", "줄여", "더 작게"]),
        "pitch": (["높게", "음 올려", "높여"], ["낮게", "음 내려", "낮춰"]),
        "length": (["길게", "늘려", "더 길게"], ["짧게", "줄여서 짧게", "더 짧게"]),
        "speed": (["빠르게", "더 빠르게", "빨리"], ["느리게", "더 느리게", "천천히"]),
        "deictic": ["이거", "이 소리", "여기", "이것"], "far": ["저거", "저 소리", "저기"],
        "again": ["아까처럼", "방금처럼"], "neighbor": ["아니 그거 말고 옆에 거", "옆에 거"],
        "bass": ["베이스", "낮은 소리"], "brightest": ["제일 밝은 거", "밝은 소리"], "loudest": ["제일 큰 거", "큰 소리"],
        "amount": ["이만큼"], "fill": ["좀", "조금", ""],
    },
    "test": {
        "bright": (["쨍하게", "선명하게"], ["먹먹하게", "둔하게"]),
        "level": (["볼륨 올려", "세게"], ["볼륨 내려", "약하게"]),
        "pitch": (["키 올려", "위로"], ["키 내려", "아래로"]),
        "length": (["여운 길게", "꼬리 늘려"], ["여운 짧게", "꼬리 줄여"]),
        "speed": (["템포 올려", "급하게"], ["템포 내려", "여유롭게"]),
        "deictic": ["요거", "이 녀석"], "far": ["그거", "그 소리"],
        "again": ["아까랑 똑같이", "전처럼"], "neighbor": ["아 그 옆에", "말고 바로 옆"],
        "bass": ["저음", "제일 낮은 거"], "brightest": ["제일 쨍한 거", "높은 소리"], "loudest": ["제일 센 거", "시끄러운 거"],
        "amount": ["요만큼"], "fill": ["살짝", "", "약간"],
    },
}


def load_works(path="var/rec5-all.jsonl"):
    W = []
    for l in open(path):
        r = json.loads(l)
        vs = []
        for k in r["voices"]:
            b = r["base"].get(str(k))
            if b:
                vs.append({"k": k, "level": b["level_db"], "bright": math.log2(max(b["bright_hz"], 20)), "events": b["events_per_s"]})
        if len(vs) >= 3:
            W.append({"seed": r["seed"], "voices": vs})
    return W


def scene(rng, n):
    """objects laid out on a 2-D canvas (normalised), not overlapping too much."""
    P = []
    while len(P) < n:
        p = rng.uniform(0.1, 0.9, 2)
        if all(np.linalg.norm(p - q) > 0.18 for q in P):
            P.append(p)
    return np.array(P)


def pointer(rng, pos, t0, t1, target, T, jitter, occl):
    """60 Hz trajectory: wander, move to the target around the deictic word, dwell, drift away. NaN = tracking lost."""
    ts = np.arange(0, T, 1 / 60); xy = np.zeros((len(ts), 2)); cur = rng.uniform(0.1, 0.9, 2)
    arrive = t0 - rng.uniform(0.15, 0.5) + jitter; leave = t1 + rng.uniform(0.2, 0.8) + jitter
    for i, t in enumerate(ts):
        goal = pos[target] if (target is not None and arrive <= t <= leave) else cur
        cur = cur + 0.25 * (goal - cur) + rng.normal(0, 0.006, 2)
        xy[i] = cur
    if occl:
        a = rng.uniform(t0 - 0.2, t0 + 0.1); xy[(ts > a) & (ts < a + occl)] = np.nan
    return ts, xy


def make_case(rng, work, split, hist=None, lex=None):
    L = LEX[lex or split]; vs = work["voices"]; n = len(vs); pos = scene(rng, n)
    kind = rng.choice(["deictic", "far", "again", "neighbor", "bass", "brightest", "loudest", "amount"], p=[.22, .12, .12, .12, .1, .1, .1, .12])
    attr = str(rng.choice(ATTR)); d = int(rng.choice([1, -1])); mag = 1.0
    words, target = [], None
    say = lambda w, t: words.append((w, round(t, 3)))  # noqa: E731
    t = rng.uniform(0.3, 1.0); prev = hist or {"target": int(rng.integers(n)), "attr": str(rng.choice(ATTR)), "dir": int(rng.choice([1, -1]))}
    if kind in ("deictic", "far", "amount"):
        target = int(rng.integers(n)); w = str(rng.choice(L["deictic"] if kind != "far" else L["far"]))
        t_d = t; say(w, t); t += 0.35
    elif kind == "again":
        target = int(rng.integers(n)); attr, d = prev["attr"], prev["dir"]
        w = str(rng.choice(L["deictic"])); t_d = t; say(w, t); t += 0.35; say(str(rng.choice(L["again"])), t); t += 0.4
    elif kind == "neighbor":
        p0 = pos[prev["target"]]; dist = [np.linalg.norm(pos[j] - p0) if j != prev["target"] else 9 for j in range(n)]
        target = int(np.argmin(dist)); attr, d = prev["attr"], prev["dir"]
        t_d = None; say(str(rng.choice(L["neighbor"])), t); t += 0.6
    else:
        key = {"bass": "bright", "brightest": "bright", "loudest": "level"}[kind]
        vals = np.array([v[key] for v in vs]); target = int(np.argmin(vals) if kind == "bass" else np.argmax(vals))
        t_d = None; say(str(rng.choice(L[kind])), t); t += 0.45
    if kind not in ("again", "neighbor"):
        f = str(rng.choice(L["fill"]))
        if f:
            say(f, t); t += 0.25
        if kind == "amount":
            say(str(rng.choice(L["amount"])), t); t += 0.3; mag = float(np.round(rng.uniform(0.3, 2.5), 2))
        say(str(rng.choice(L[attr][0 if d > 0 else 1])), t); t += 0.5
    T = t + 0.8
    pt = target if kind in ("deictic", "far", "amount", "again") else None
    distract = None if pt is not None else (int(rng.integers(n)) if rng.random() < 0.5 else None)  # idle hand waving at another object
    jitter = float(rng.normal(0, 0.12 if split == "train" else 0.25)); occl = float(rng.choice([0, 0, 0.3, 0.6])) if split == "test" else float(rng.choice([0, 0, 0, 0.3]))
    ts, xy = pointer(rng, pos, t_d if t_d is not None else 0.5, (t_d or 0.5) + 0.3, pt if pt is not None else distract, T, jitter, occl)
    pinch = None
    if kind == "amount":
        pinch = {"t": round(t_d + 0.5, 3), "ratio": mag}
    return {"seed": work["seed"], "split": split, "kind": str(kind), "n": n, "pos": pos.round(4).tolist(),
            "voices": [{"level": v["level"], "bright": v["bright"]} for v in vs], "words": words,
            "ptr_t": ts.round(4).tolist(), "ptr": [None if np.isnan(p[0]) else [round(float(p[0]), 4), round(float(p[1]), 4)] for p in xy],
            "pinch": pinch, "history": prev, "gold": {"target": target, "attr": attr, "dir": d, "mag": mag}}


# ---------------- R: deterministic late fusion ----------------
def lex_all():
    m = {}
    for split in LEX.values():
        for a in ATTR:
            for w in split[a][0]:
                m[w] = (a, 1)
            for w in split[a][1]:
                m[w] = (a, -1)
    return m


TRAIN_LEX = {}
for a in ATTR:
    for w in LEX["train"][a][0]:
        TRAIN_LEX[w] = (a, 1)
    for w in LEX["train"][a][1]:
        TRAIN_LEX[w] = (a, -1)


def ptr_at(c, t, win=0.4):
    ts = np.array(c["ptr_t"]); P = c["ptr"]; best = None
    for i in np.argsort(np.abs(ts - t)):
        if abs(ts[i] - t) > win:
            break
        if P[i] is not None:
            best = np.array(P[i]); break
    return best


def rules(c, lexicon=None):
    """the cascade a careful engineer would write (with the training vocabulary only)."""
    lexicon = lexicon or TRAIN_LEX; L = LEX["train"]; pos = np.array(c["pos"]); words = [w for w, _ in c["words"]]
    attr, d = None, None
    for w in words:
        if w in lexicon:
            attr, d = lexicon[w]
    tgt = None; text = " ".join(words)
    if any(w in L["again"] for w in words) or any(w in L["neighbor"] for w in words):
        attr, d = c["history"]["attr"], c["history"]["dir"]
    if any(w in L["neighbor"] for w in words):
        p0 = pos[c["history"]["target"]]; dist = [np.linalg.norm(q - p0) if j != c["history"]["target"] else 9 for j, q in enumerate(pos)]
        tgt = int(np.argmin(dist))
    elif any(w in L["bass"] for w in words):
        tgt = int(np.argmin([v["bright"] for v in c["voices"]]))
    elif any(w in L["brightest"] for w in words):
        tgt = int(np.argmax([v["bright"] for v in c["voices"]]))
    elif any(w in L["loudest"] for w in words):
        tgt = int(np.argmax([v["level"] for v in c["voices"]]))
    else:
        td = next((t for w, t in c["words"] if w in L["deictic"] + L["far"]), None)
        p = ptr_at(c, td) if td is not None else None
        if p is not None:
            tgt = int(np.argmin(np.linalg.norm(pos - p, axis=1)))
    mag = c["pinch"]["ratio"] if c["pinch"] and any(w in L["amount"] for w in words) else 1.0
    return {"target": tgt, "attr": attr, "dir": d, "mag": mag}, text


def score(pred, gold):
    t = pred["target"] == gold["target"]; a = pred["attr"] == gold["attr"] and pred["dir"] == gold["dir"]
    m = abs(math.log(max(pred["mag"], 1e-3) / gold["mag"])) < 0.15
    return {"target": t, "attr": a, "full": bool(t and a and m)}


# ---------------- L / H: learned joint model ----------------
def build_vocab(cases):
    v = {"<pad>": 0, "<unk>": 1}
    for c in cases:
        for w, _ in c["words"]:
            for ch in w.replace(" ", "_"):
                v.setdefault(ch, len(v))
    return v


PHR = {}  # EMB-G: phrase -> frozen pretrained vector (COREF_EMB=npz[:layer]); empty = original model


def load_phrase_vectors():
    spec = os.environ.get("COREF_EMB")
    if not spec or PHR:
        return
    path, layer = (spec.split(":") + ["mid"])[:2]; z = np.load(path, allow_pickle=True)
    V = z[layer].astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
    PHR.update({str(p): v for p, v in zip(z["phrases"], V)})


def encode(c, vocab, hybrid):
    """tokens: words (char-bag + time), pointer samples (xy + time + valid, every 4th), candidates (pos, voice features,
    history flags, and for H the rule evidence: distance to pointer at each word time, rule target vote)."""
    W = []
    for w, t in c["words"]:
        ids = [vocab.get(ch, 1) for ch in w.replace(" ", "_")][:8]
        W.append((ids + [0] * (8 - len(ids)), t, PHR.get(w) if PHR else None))
    ts = c["ptr_t"]; P = []
    for i in range(0, len(ts), 4):
        p = c["ptr"][i]
        P.append([p[0], p[1], ts[i], 1.0] if p is not None else [0, 0, ts[i], 0.0])
    pos = np.array(c["pos"]); vb = np.array([v["bright"] for v in c["voices"]]); vl = np.array([v["level"] for v in c["voices"]])
    C = []
    rp, _ = rules(c) if hybrid else (None, None)
    for j in range(c["n"]):
        f = [pos[j][0], pos[j][1], (vb[j] - vb.mean()) / (vb.std() + 1e-6), (vl[j] - vl.mean()) / (vl.std() + 1e-6),
             float(j == np.argmin(vb)), float(j == np.argmax(vb)), float(j == np.argmax(vl)), float(j == c["history"]["target"])]
        f += [float(c["history"]["attr"] == a) for a in ATTR] + [float(c["history"]["dir"])]  # what was done last (for "again" / "neighbour")
        if hybrid:
            ds = []
            for w, t in c["words"]:
                p = ptr_at(c, t); ds.append(float(np.linalg.norm(pos[j] - p)) if p is not None else 1.5)
            ds = (ds + [1.5] * 6)[:6]
            p0 = pos[c["history"]["target"]]
            f += ds + [float(np.linalg.norm(pos[j] - p0)), float(rp["target"] == j)]
        C.append(f)
    return W, P, C, (c["pinch"]["ratio"] if c["pinch"] else 1.0)


def model_cls():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, nv, cdim, d=96, edim=0):
            super().__init__()
            self.ch = nn.Embedding(nv, 32, padding_idx=0); self.wp = nn.Linear(32 * 8 + 1, d)
            self.ep = nn.Linear(edim, d) if edim else None
            self.pp = nn.Linear(4, d); self.cp = nn.Linear(cdim, d); self.typ = nn.Embedding(3, d)
            enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
            self.tf = nn.TransformerEncoder(enc, 2)
            self.tgt = nn.Linear(d, 1); self.attr = nn.Linear(d, len(ATTR) * 2); self.amt = nn.Linear(d, 1)

        def forward(self, b):
            import torch
            w = self.ch(b["wid"]).flatten(2); w = self.wp(torch.cat([w, b["wt"].unsqueeze(-1)], -1)) + self.typ.weight[0]
            if self.ep is not None:
                w = w + self.ep(b["we"])
            p = self.pp(b["p"]) + self.typ.weight[1]; c = self.cp(b["c"]) + self.typ.weight[2]
            x = torch.cat([w, p, c], 1); m = torch.cat([b["wm"], b["pm"], b["cm"]], 1)
            h = self.tf(x, src_key_padding_mask=~m)
            nw, npp = w.shape[1], p.shape[1]; hc = h[:, nw + npp:]
            tl = self.tgt(hc).squeeze(-1).masked_fill(~b["cm"], -1e9)
            pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
            return tl, self.attr(pooled), self.amt(pooled).squeeze(-1)
    return Net


def collate(items):
    import torch
    B = len(items); nw = max(len(i[0]) for i in items); npp = max(len(i[1]) for i in items); nc = max(len(i[2]) for i in items); cd = len(items[0][2][0])
    wid = torch.zeros(B, nw, 8, dtype=torch.long); wt = torch.zeros(B, nw); wm = torch.zeros(B, nw, dtype=torch.bool)
    p = torch.zeros(B, npp, 4); pm = torch.zeros(B, npp, dtype=torch.bool); c = torch.zeros(B, nc, cd); cm = torch.zeros(B, nc, dtype=torch.bool)
    pr = torch.zeros(B); ed = next((len(x[2]) for i in items for x in i[0] if x[2] is not None), 0); we = torch.zeros(B, nw, ed)
    for b, (W, P, C, ratio) in enumerate(items):
        for i, (ids, t, e) in enumerate(W):
            wid[b, i] = torch.tensor(ids); wt[b, i] = t; wm[b, i] = True
            if e is not None:
                we[b, i] = torch.from_numpy(e)
        p[b, :len(P)] = torch.tensor(P); pm[b, :len(P)] = True
        c[b, :len(C)] = torch.tensor(C); cm[b, :len(C)] = True; pr[b] = math.log(ratio)
    return {"we": we, "wid": wid, "wt": wt, "wm": wm, "p": p, "pm": pm, "c": c, "cm": cm, "pinch": pr}


def train(out, path, hybrid, epochs=30, seed=0):
    import torch
    torch.manual_seed(seed); random.seed(seed); torch.set_num_threads(1)
    load_phrase_vectors(); cases = [json.loads(l) for l in open(path)]; vocab = build_vocab(cases)
    X = [encode(c, vocab, hybrid) for c in cases]
    Y = [(c["gold"]["target"], ATTR.index(c["gold"]["attr"]) * 2 + (0 if c["gold"]["dir"] > 0 else 1), math.log(c["gold"]["mag"])) for c in cases]
    Net = model_cls(); edim = len(next(iter(PHR.values()))) if PHR else 0; net = Net(len(vocab), len(X[0][2][0]), edim=edim); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    idx = list(range(len(X)))
    for ep in range(epochs):
        random.shuffle(idx); tot = 0
        for i in range(0, len(idx), 64):
            bi = idx[i:i + 64]; b = collate([X[j] for j in bi])
            tl, al, am = net(b)
            yt = torch.tensor([Y[j][0] for j in bi]); ya = torch.tensor([Y[j][1] for j in bi]); ym = torch.tensor([Y[j][2] for j in bi])
            # magnitude = pinch ratio when the amount word is said: learned gate on the measured ratio, not a guess
            loss = nn_ce(tl, yt) + nn_ce(al, ya) + ((am * b["pinch"] - ym) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        if ep % 10 == 9:
            print(json.dumps({"epoch": ep, "loss": round(tot / (len(idx) / 64), 4)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), Path(out) / "net.pt"); Path(out, "meta.json").write_text(json.dumps({"vocab": vocab, "hybrid": hybrid, "cdim": len(X[0][2][0]), "edim": edim, "emb": os.environ.get("COREF_EMB", "")}))


def nn_ce(a, b):
    import torch.nn.functional as F
    return F.cross_entropy(a, b)


def evaluate(model_dir, path, out):
    import torch
    torch.set_num_threads(1)
    cases = [json.loads(l) for l in open(path)]
    res = {"R": [], "R_lat_ms": []}
    for c in cases:
        t0 = time.perf_counter(); p, _ = rules(c); res["R_lat_ms"].append((time.perf_counter() - t0) * 1000); res["R"].append(score(p, c["gold"]))
    for md in model_dir.split(","):
        meta = json.loads(Path(md, "meta.json").read_text()); Net = model_cls(); net = Net(len(meta["vocab"]), meta["cdim"], edim=meta.get("edim", 0))
        if meta.get("emb"):
            PHR.clear(); os.environ["COREF_EMB"] = meta["emb"]; load_phrase_vectors()
        else:
            PHR.clear()
        net.load_state_dict(torch.load(Path(md) / "net.pt")); net.eval(); name = Path(md).name; res[name] = []; res[name + "_lat_ms"] = []
        for c in cases:
            t0 = time.perf_counter()
            with torch.no_grad():
                b = collate([encode(c, meta["vocab"], meta["hybrid"])]); tl, al, am = net(b)
            a = int(al.argmax()); mag = float(math.exp(float(am[0]) * float(b["pinch"][0])))
            pred = {"target": int(tl.argmax()), "attr": ATTR[a // 2], "dir": 1 if a % 2 == 0 else -1, "mag": mag}
            res[name + "_lat_ms"].append((time.perf_counter() - t0) * 1000); res[name].append(score(pred, c["gold"]))
    summ = {}
    for k in [k for k in res if not k.endswith("_ms")]:
        S = res[k]; summ[k] = {m: round(float(np.mean([s[m] for s in S])), 3) for m in ("target", "attr", "full")}
        summ[k]["p95_ms"] = round(float(np.percentile(res[k + "_lat_ms"], 95)), 2)
        kinds = sorted({c["kind"] for c in cases})
        summ[k]["full_by_kind"] = {kd: round(float(np.mean([s["full"] for s, c in zip(S, cases) if c["kind"] == kd])), 3) for kd in kinds}
    summ["n"] = len(cases)
    Path(out).write_text(json.dumps({"summary": summ, "items": {k: [s["full"] for s in v] for k, v in res.items() if not k.endswith("_ms")}}, indent=1))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "make":
        rng = np.random.default_rng(int(a[3])); W = load_works(); split = "test" if "--test" in a else "train"
        ws = [w for w in W if (w["seed"] % 5 == 0) == (split == "test")]  # disjoint works for test
        lex = "test" if "--paraphrase" in a else "train"
        with open(a[2], "w") as f:
            for i in range(int(a[4])):
                f.write(json.dumps(make_case(rng, ws[int(rng.integers(len(ws)))], split, lex=lex), ensure_ascii=False) + "\n")
    elif a[1] == "rules":
        C = [json.loads(l) for l in open(a[2])]; S = [score(rules(c)[0], c["gold"]) for c in C]
        print({m: round(float(np.mean([s[m] for s in S])), 3) for m in ("target", "attr", "full")})
    elif a[1] in ("train", "train-h"):
        train(a[2], a[3], hybrid=a[1] == "train-h")
    elif a[1] == "eval":
        evaluate(a[2], a[3], a[4])
