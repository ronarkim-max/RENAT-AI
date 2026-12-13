"""Tiny world model (surrogate) of one Table work: parameter configuration -> measured sound summary.

  fit   : k-fold held-out R^2 of several small regressors (no test configuration is ever seen in training)
  plan  : search the surrogate for multi-parameter edits that reach a target change, then verify the top candidates
          with real Table renders (the surrogate is never trusted without a render)

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/world_model.py fit  <base_work> <data.jsonl> <out.json> [map.json]
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/world_model.py plan <base_work> <data.jsonl> <out.json> <budget> <map.json> [hybrid|map]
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


def encode(c, value):
    """log2 ratio for positive defaults; for zero/negative defaults a span-normalized offset on a comparable scale."""
    _, _, v0, lo, hi = c
    if v0 > 0:
        return float(np.log2(max(value, 1e-9) / v0))
    return float(4.0 * (value - v0) / max(hi - lo, 1e-9))


def decode(c, x):
    _, _, v0, lo, hi = c
    v = v0 * 2 ** x if v0 > 0 else v0 + x * (hi - lo) / 4.0
    return float(np.clip(v, lo, hi))


def map_rows(base, path, ctrls):
    """Single-edit perturbation map (scripts/causal_map.py output) as extra rows."""
    key = {(c[0], c[1]): j for j, c in enumerate(ctrls)}
    d = json.load(open(path))
    X, Y = [], []
    for r in d["rows"]:
        if not r.get("ok") or (r["node"], r["param"]) not in key:
            continue
        x = np.zeros(len(ctrls))
        j = key[(r["node"], r["param"])]
        x[j] = encode(ctrls[j], r["to"])
        X.append(x)
        Y.append([r["sound"][f] for f in FEATS])
    return np.array(X), np.array(Y), np.array([d["base"][f] for f in FEATS])


class Additive:
    """Sum of per-parameter 1-D effects (piecewise-linear basis), no interactions. Ridge on raw basis (no rescaling)."""
    KNOTS = (-1.0, 0.0, 1.0)

    def _phi(self, X):
        cols = [X] + [np.maximum(X - k, 0) for k in self.KNOTS] + [(X != 0).astype(float)]
        return np.hstack(cols)

    def fit(self, X, Y):
        from sklearn.linear_model import RidgeCV
        self.m = RidgeCV(alphas=np.logspace(-3, 3, 13), fit_intercept=True).fit(self._phi(X), Y)
        return self

    def predict(self, X):
        return self.m.predict(self._phi(X))


class MapAdditive:
    """Zero-shot: base + sum over edited params of the single-edit delta, interpolated from the map (no training on world rows)."""

    def __init__(self, MX, MY, base):
        self.base = base
        self.pts = {}
        for x, y in zip(MX, MY):
            j = int(np.nonzero(x)[0][0]) if x.any() else None
            if j is None:
                continue
            self.pts.setdefault(j, [(0.0, np.zeros_like(base))]).append((float(x[j]), y - base))

    def fit(self, X, Y):
        return self

    def predict(self, X):
        out = np.tile(self.base, (len(X), 1)).astype(float)
        for i, x in enumerate(X):
            for j in np.nonzero(x)[0]:
                p = sorted(self.pts.get(j, []), key=lambda t: t[0])
                if len(p) < 2:
                    continue
                xs = np.array([t[0] for t in p]); ds = np.array([t[1] for t in p])
                out[i] += np.array([np.interp(x[j], xs, ds[:, k]) for k in range(len(self.base))])
        return out


class Hybrid:
    """MapAdditive zero-shot prior + ExtraTrees on the residual (interactions) learned from world rows."""

    def __init__(self, MX, MY, base):
        self.prior = MapAdditive(MX, MY, base)

    def fit(self, X, Y):  # Y in raw units here
        from sklearn.ensemble import ExtraTreesRegressor
        self.sd = Y.std(0) + 1e-9
        self.r = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=2, random_state=0)
        self.r.fit(X, (Y - self.prior.predict(X)) / self.sd)
        return self

    def predict(self, X):
        return self.prior.predict(X) + self.r.predict(X) * self.sd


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
            x[j] = encode(ctrls[j], op["value"])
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


def fit(base, data, out, mapfile=None):
    from sklearn.model_selection import KFold
    ctrls, X, Y = load(base, data)
    MX, MY, mbase = map_rows(base, mapfile, ctrls) if mapfile else (np.zeros((0, len(ctrls))), np.zeros((0, len(FEATS))), None)
    mu, sd = Y.mean(0), Y.std(0) + 1e-9
    res = {"n": len(X), "map_rows": len(MX), "params": len(ctrls), "models": {}}
    zoo = {k: v for k, v in models().items() if k in ("extratrees", "hgb")}
    zoo["additive"] = Additive
    variants = [(n, mk, False) for n, mk in zoo.items()] + ([(n + "+map", mk, True) for n, mk in zoo.items()] if len(MX) else [])
    if len(MX):
        variants.append(("map_additive_zeroshot", lambda: MapAdditive(MX, MY, mbase), None))
        variants.append(("hybrid_map+residual_trees", lambda: Hybrid(MX, MY, mbase), "raw"))
    for name, mk, use_map in variants:
        pred = np.zeros_like(Y)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            m = mk()
            if use_map is None:
                pred[te] = m.predict(X[te])
                continue
            if use_map == "raw":
                pred[te] = m.fit(X[tr], Y[tr]).predict(X[te])
                continue
            Xt, Yt = (np.vstack([X[tr], MX]), np.vstack([Y[tr], MY])) if use_map else (X[tr], Y[tr])
            m.fit(Xt, (Yt - mu) / sd)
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

ISO = {"level_db": 1.0, "level_range_db": 0.5, "bright_hz": 60.0, "events_per_s": 0.2, "lr_corr": 0.01}
TARGETS_ISO = {  # change one thing, keep the other main features within tolerance (side-effect-free edits)
    "level_moves_iso": ("level_range_db", +1, {k: v for k, v in ISO.items() if k != "level_range_db"}),
    "brighter_iso": ("bright_hz", +1, {k: v for k, v in ISO.items() if k != "bright_hz"}),
    "wider_iso": ("lr_corr", -1, {k: v for k, v in ISO.items() if k != "lr_corr"}),
    "denser_iso": ("events_per_s", +1, {k: v for k, v in ISO.items() if k != "events_per_s"}),
}


def plan(base, data, out, budget=20000, mapfile=None, model="hybrid"):
    ctrls, X, Y = load(base, data)
    MX, MY, mbase = map_rows(base, mapfile, ctrls)
    m = Hybrid(MX, MY, mbase).fit(X, Y) if model == "hybrid" else MapAdditive(MX, MY, mbase)
    base_sound, base_lufs = render(base, [])
    b = np.array([base_sound[f] for f in FEATS])
    rng = np.random.default_rng(1)
    # candidate configs: sparse (1-4 params), values from the same range as the data
    t0 = time.perf_counter()
    C = np.zeros((budget, len(ctrls)))
    for i in range(budget):
        k = rng.integers(1, 5)
        for j in rng.choice(len(ctrls), size=k, replace=False):
            C[i, j] = rng.uniform(-2, 2) if ctrls[j][2] > 0 else encode(ctrls[j], rng.uniform(ctrls[j][3], min(ctrls[j][4], ctrls[j][3] + max(1, (ctrls[j][4] - ctrls[j][3]) * 0.25))))
    P = m.predict(C)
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
                nid, pid = ctrls[j][0], ctrls[j][1]
                val = decode(ctrls[j], C[i, j])
                ops.append({"op": "setParam", "node": nid, "param": pid, "value": round(val, 6)})
            s, lufs = render(base, ops)
            verified.append({"ops": ops, "predicted": {f: round(float(P[i, k]), 3) for k, f in enumerate(FEATS)},
                             "rendered": s, "lufs": lufs,
                             "target_gain": round(sign * (s[feat] - base_sound[feat]), 3),
                             "constraints_ok": all(abs(s[cf] - base_sound[cf]) <= lim for cf, lim in cons.items())})
        res["targets"][name] = verified
        Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: [(v["target_gain"], v["constraints_ok"]) for v in vs] for k, vs in res["targets"].items()}))


def active(base, mapfile, out, rounds=3, per=4, seed=2, targets=None):
    """WM-1b: render-in-the-loop search from the single-edit map only (no random world rows)."""
    ctrls = art_loop._numeric_controls(art_loop.view(base))
    MX, MY, mbase = map_rows(base, mapfile, ctrls)
    base_sound, base_lufs = render(base, [])
    b = np.array([base_sound[f] for f in FEATS])
    rng = np.random.default_rng(seed)

    def rand_cands(n):
        C = np.zeros((n, len(ctrls)))
        for i in range(n):
            for j in rng.choice(len(ctrls), size=rng.integers(1, 7), replace=False):
                C[i, j] = rng.uniform(-2, 2) if ctrls[j][2] > 0 else encode(ctrls[j], rng.uniform(ctrls[j][3], min(ctrls[j][4], ctrls[j][3] + max(1, (ctrls[j][4] - ctrls[j][3]) * 0.25))))
        return C

    def to_ops(x):
        return [{"op": "setParam", "node": ctrls[j][0], "param": ctrls[j][1], "value": round(decode(ctrls[j], x[j]), 6)} for j in np.nonzero(x)[0]]

    res = {"base": base_sound, "rounds": rounds, "per": per, "targets": {}}
    for name, (feat, sign, cons) in (targets or TARGETS).items():
        fi = FEATS.index(feat)
        AX, AY, log = np.zeros((0, len(ctrls))), np.zeros((0, len(FEATS))), []
        for rd in range(rounds):
            m = Hybrid(MX, MY, mbase).fit(AX, AY) if len(AX) >= 4 else MapAdditive(MX, MY, mbase)
            C = rand_cands(20000)
            if log:
                okl = [e for e in log if e["constraints_ok"]] or log
                bx = np.array(max(okl, key=lambda e: e["target_gain"])["x"])
                L = np.tile(bx, (5000, 1)) + rng.normal(0, 0.3, (5000, len(ctrls))) * (bx != 0)
                for i in range(5000):  # occasionally add one new parameter
                    if rng.random() < 0.3:
                        L[i, rng.integers(len(ctrls))] += rng.uniform(-1, 1)
                C = np.vstack([C, L])
            P = m.predict(C)
            ok = np.ones(len(C), bool)
            for cf, lim in cons.items():
                ok &= np.abs(P[:, FEATS.index(cf)] - b[FEATS.index(cf)]) <= lim
            score = np.where(ok, sign * (P[:, fi] - b[fi]), -np.inf)
            for i in np.argsort(-score)[:per]:
                s, lufs = render(base, to_ops(C[i]))
                e = {"round": rd, "x": C[i].tolist(), "ops": to_ops(C[i]), "predicted_gain": round(float(score[i]), 4), "rendered": s,
                     "target_gain": round(sign * (s[feat] - base_sound[feat]), 4),
                     "constraints_ok": all(abs(s[cf] - base_sound[cf]) <= lim for cf, lim in cons.items())}
                log.append(e)
                AX = np.vstack([AX, C[i]]); AY = np.vstack([AY, [s[f] for f in FEATS]])
        okl = [e for e in log if e["constraints_ok"]]
        res["targets"][name] = {"best": max((e["target_gain"] for e in okl), default=None), "renders": len(log),
                                "per_round_best": [max((e["target_gain"] for e in okl if e["round"] == r), default=None) for r in range(rounds)],
                                "log": [{k: v for k, v in e.items() if k != "x"} for e in log]}
        Path(out).write_text(json.dumps(res, indent=1))
        print(name, res["targets"][name]["best"], res["targets"][name]["per_round_best"], flush=True)


if __name__ == "__main__" and sys.argv[1] == "active":
    active(sys.argv[2], sys.argv[3], sys.argv[4], targets=TARGETS_ISO if (len(sys.argv) > 5 and sys.argv[5] == "iso") else None)
elif __name__ == "__main__":
    cmd, base, data, out = sys.argv[1:5]
    if cmd == "fit":
        fit(base, data, out, sys.argv[5] if len(sys.argv) > 5 else None)
    else:
        plan(base, data, out, int(sys.argv[5]), sys.argv[6], sys.argv[7] if len(sys.argv) > 7 else "hybrid")
