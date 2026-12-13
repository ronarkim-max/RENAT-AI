"""Tiny world model (surrogate) of one Table work: parameter configuration -> measured sound summary.

  fit   : k-fold held-out R^2 of several small regressors (no test configuration is ever seen in training)
  plan  : search the surrogate for multi-parameter edits that reach a target change, then verify the top candidates
          with real Table renders (the surrogate is never trusted without a render)

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/world_model.py fit  <base_work> <data.jsonl> <out.json>
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/world_model.py plan <base_work> <data.jsonl> <out.json> [budget=20000]
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_map import summary  # noqa: E402
from genesis import art_loop  # noqa: E402

FEATS = ["level_db", "level_range_db", "bright_hz", "events_per_s", "lr_corr", "level_slope_db", "bright_slope_oct"]


def load(base: str, path: str):
    ctrls = art_loop._numeric_controls(art_loop.view(base))
    key = {(c[0], c[1]): j for j, c in enumerate(ctrls)}
    rows = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("ok") and r.get("sound"):
            rows[r["i"]] = r
    X, Y = [], []
    for r in rows.values():
        x = np.zeros(len(ctrls))
        for op in r["ops"]:
            j = key[(op["node"], op["param"])]
            v0 = ctrls[j][2]
            x[j] = np.log2(max(op["value"], 1e-6) / v0) if v0 > 0 else op["value"]
        X.append(x)
        Y.append([r["sound"][f] for f in FEATS])
    return ctrls, np.array(X), np.array(Y)


def models():
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "extratrees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=0),
        "hgb": lambda: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-3, max_iter=3000, random_state=0)),
    }


def fit(base, data, out):
    from sklearn.model_selection import KFold
    ctrls, X, Y = load(base, data)
    mu, sd = Y.mean(0), Y.std(0) + 1e-9
    res = {"n": len(X), "params": len(ctrls), "models": {}}
    for name, mk in models().items():
        pred = np.zeros_like(Y)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            m = mk()
            m.fit(X[tr], (Y[tr] - mu) / sd)
            pred[te] = m.predict(X[te]) * sd + mu
        r2 = 1 - ((pred - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        res["models"][name] = {f: round(float(v), 3) for f, v in zip(FEATS, r2)}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def render(base, ops):
    d = tempfile.mkdtemp(prefix="wmv-")
    try:
        w = str(Path(d) / "work")
        shutil.copytree(base, w)
        r = art_loop.render(w, str(Path(d) / "r.wav"), ops)
        return summary(str(Path(d) / "r.wav")), (r.get("loudness") or {}).get("integrated_lufs")
    finally:
        shutil.rmtree(d, ignore_errors=True)


TARGETS = {
    # name: (feature to raise (+) or lower (-), constraints: feature -> max absolute change vs base)
    "level_moves": ("level_range_db", +1, {"level_db": 2.0}),
    "brighter_same_level": ("bright_hz", +1, {"level_db": 1.0}),
    "wider_same_level": ("lr_corr", -1, {"level_db": 1.0}),
    "rising_brightness": ("bright_slope_oct", +1, {"level_db": 2.0}),
}


def plan(base, data, out, budget=20000):
    ctrls, X, Y = load(base, data)
    mu, sd = Y.mean(0), Y.std(0) + 1e-9
    m = models()["extratrees"]()
    m.fit(X, (Y - mu) / sd)
    base_sound, base_lufs = render(base, [])
    b = np.array([base_sound[f] for f in FEATS])
    rng = np.random.default_rng(1)
    # candidate configs: sparse (1-4 params), values from the same range as the data
    t0 = time.perf_counter()
    C = np.zeros((budget, len(ctrls)))
    for i in range(budget):
        k = rng.integers(1, 5)
        for j in rng.choice(len(ctrls), size=k, replace=False):
            C[i, j] = rng.uniform(-2, 2) if ctrls[j][2] > 0 else rng.uniform(ctrls[j][3], min(ctrls[j][4], ctrls[j][3] + 1))
    P = m.predict(C) * sd + mu
    search_s = time.perf_counter() - t0
    res = {"base": base_sound, "base_lufs": base_lufs, "search_candidates": budget, "search_seconds": round(search_s, 2), "targets": {}}
    for name, (feat, sign, cons) in TARGETS.items():
        fi = FEATS.index(feat)
        ok = np.ones(budget, bool)
        for cf, lim in cons.items():
            ok &= np.abs(P[:, FEATS.index(cf)] - b[FEATS.index(cf)]) <= lim
        score = np.where(ok, sign * (P[:, fi] - b[fi]), -np.inf)
        top = np.argsort(-score)[:3]
        verified = []
        for i in top:
            ops = []
            for j in np.nonzero(C[i])[0]:
                nid, pid, v0, lo, hi = ctrls[j]
                val = float(np.clip(v0 * 2 ** C[i, j], lo, hi)) if v0 > 0 else float(np.clip(C[i, j], lo, hi))
                ops.append({"op": "setParam", "node": nid, "param": pid, "value": round(val, 6)})
            s, lufs = render(base, ops)
            verified.append({"ops": ops, "predicted": {f: round(float(P[i, k]), 3) for k, f in enumerate(FEATS)},
                             "rendered": s, "lufs": lufs,
                             "target_gain": round(sign * (s[feat] - base_sound[feat]), 3),
                             "constraints_ok": all(abs(s[cf] - base_sound[cf]) <= lim for cf, lim in cons.items())})
        res["targets"][name] = verified
        Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: [(v["target_gain"], v["constraints_ok"]) for v in vs] for k, vs in res["targets"].items()}))


if __name__ == "__main__":
    cmd, base, data, out = sys.argv[1:5]
    if cmd == "fit":
        fit(base, data, out)
    else:
        plan(base, data, out, int(sys.argv[5]) if len(sys.argv) > 5 else 20000)
