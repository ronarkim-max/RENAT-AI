"""FUSION-1 diagnosis: does the frozen WM-2 per-node latent carry answer-relevant information beyond node identity?
Training works only (7000-7299, the fusion training pool); no test or holdout item is read.
Task: for each (work, intent) with a successful reference edit, rank the work's nodes; target = nodes the edit touched.
Probes (logistic regression, per-node score, split by work): A type+intent, B latent+intent, C type+latent+intent.
If B ≈ chance and C ≈ A, the sender carries nothing the receiver could use (sender bottleneck)."""
import ast, json, re, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

st = np.load("var/wm-fusion-states-v2.npz")
R = [json.loads(l) for l in open("var/wm3b-train.jsonl")]
mods, intents, samples = {}, {}, []
for w in R:
    sd = int(w["seed"]); key = f"w{sd}"
    if key + "_h" not in st.files:
        continue
    H = st[key + "_h"]; ids = [str(x) for x in st[key + "_ids"]]
    typ = {m.group(1): m.group(2) for m in re.finditer(r"^(\w+) = (\w+)\(", w["act"], re.M)}
    rows = w["rows"] if isinstance(w["rows"], list) else ast.literal_eval(w["rows"])
    for r in rows:
        if not r.get("success") or not r.get("ops"):
            continue
        tgt = {o["node"] for o in r["ops"] if "node" in o}
        it = intents.setdefault(r["intent"], len(intents))
        nodes = [(i, n, typ.get(n, "?")) for i, n in enumerate(ids)]
        for _, _, t in nodes:
            mods.setdefault(t, len(mods))
        samples.append((sd, it, [(H[i], mods[t], int(n in tgt)) for i, n, t in nodes]))
print(len(samples), "intent-cases;", len(mods), "types;", len(intents), "intents", file=sys.stderr)

def feats(kind, h, t, it):
    f = []
    if "type" in kind:
        v = np.zeros(len(mods)); v[t] = 1; f.append(v); f.append(np.outer(v, np.eye(len(intents))[it]).ravel())
    if "lat" in kind:
        f.append(h); f.append(np.outer(h[:32], np.eye(len(intents))[it]).ravel())
    f.append(np.eye(len(intents))[it])
    return np.concatenate(f)

out = {}
tr = [s for s in samples if s[0] < 7240]; te = [s for s in samples if s[0] >= 7240]
for kind, model in [(k, m) for m in ("linear", "gbm") for k in ("type", "lat", "type+lat")]:
    X = np.array([feats(kind, h, t, it) for _, it, ns in tr for h, t, y in ns]); y = np.array([y for _, _, ns in tr for _, _, y in ns])
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(X, y) if model == "linear" else HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X, y)
    hit = []
    for _, it, ns in te:
        Xc = np.array([feats(kind, h, t, it) for h, t, _ in ns]); sc = clf.decision_function(Xc) if model == "linear" else clf.predict_proba(Xc)[:, 1]
        hit.append(int(ns[int(np.argmax(sc))][2] == 1))
    out[f"{model}:{kind}"] = {"top1": round(float(np.mean(hit)), 3), "n_cases": len(hit)}
chance = float(np.mean([np.mean([y for _, _, y in ns]) for _, _, ns in te]))
out["chance_top1"] = round(chance, 3)
print(json.dumps(out, indent=1))
