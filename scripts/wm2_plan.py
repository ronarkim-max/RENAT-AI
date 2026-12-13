"""WM-2 zero-map planning on UNSEEN works: the cross-work graph world model (no per-work map) proposes edits, real Table
renders verify; 3 rounds x 4 renders per target, the GNN prior corrected by residual trees on this work's own renders.
Baseline in the same run: random edits with the same and with a large render budget.

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm2_plan.py <model_dir> <out.json> <seed1,seed2,...> [random_budget=189]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_data as D  # noqa: E402
import wm2_model as M  # noqa: E402
from genesis import art_loop  # noqa: E402

TARGETS = {
    "level_moves": ("level_range_db", +1, {"level_db": 2.0}),
    "brighter": ("bright_hz", +1, {"level_db": 1.0}),
    "wider": ("lr_corr", -1, {"level_db": 1.0}),
    "rising_brightness": ("bright_slope_oct", +1, {"level_db": 2.0}),
}
FI = {f: i for i, f in enumerate(M.FEATS)}


def make_work(seed, d):
    w = str(Path(d) / "w")
    subprocess.run([D.NODE, "scripts/table/random_patch.ts", w, str(seed), str(D.DUR)], check=True, capture_output=True, env=os.environ, timeout=300)
    v = art_loop.view(w)
    g = D.graph_of(v)
    return w, g, D.editable(art_loop._numeric_controls(v), g)


def rand_ops(ctrls, rng, kmax=6):
    ops = []
    for j in rng.choice(len(ctrls), size=min(len(ctrls), int(rng.integers(1, kmax + 1))), replace=False):
        nid, pid, v0, lo, hi = ctrls[j]
        nv = float(np.clip(v0 * 2 ** rng.uniform(-2, 2), lo, hi)) if v0 > 0 else float(rng.uniform(lo, min(hi, lo + max(1.0, (hi - lo) * 0.25))))
        ops.append({"op": "setParam", "node": nid, "param": pid, "value": round(nv, 6)})
    return ops


def local_ops(best, ctrls, rng):
    ops = []
    for o in best:
        c = next(c for c in ctrls if c[0] == o["node"] and c[1] == o["param"])
        v = o["value"]
        nv = float(np.clip(v * 2 ** rng.normal(0, 0.3), c[3], c[4])) if v > 0 else float(np.clip(v + rng.normal(0, 0.1) * (c[4] - c[3]), c[3], c[4]))
        ops.append({**o, "value": round(nv, 6)})
    if rng.random() < 0.3:
        ops += rand_ops(ctrls, rng, 1)
    return ops


def gain(s, b, feat, sign, cons):
    return sign * (s[feat] - b[feat]), all(abs(s[c] - b[c]) <= lim for c, lim in cons.items())


def run_work(seed, m, norm, rbudget, rng):
    d = tempfile.mkdtemp(prefix="wm2p-")
    try:
        w, g, ctrls = make_work(seed, d)
        base, _ = D.render(w, [])
        out = {"seed": seed, "base": base, "n_ctrls": len(ctrls), "targets": {}, "random": []}
        # shared random-render baseline (budget rbudget), evaluated against every target afterwards
        for _ in range(rbudget):
            ops = rand_ops(ctrls, rng)
            s, _ = D.render(w, ops)
            out["random"].append({"ops": ops, "sound": s})
        pb = M.predict(m, norm, [(seed, g, [], None)])[0]
        for name, (feat, sign, cons) in TARGETS.items():
            fi = FI[feat]
            log, R_ops, R_y = [], [], []
            for rd in range(3):
                C = [rand_ops(ctrls, rng) for _ in range(3000)]
                if log:
                    okl = [e for e in log if e["ok"]] or log
                    bo = max(okl, key=lambda e: e["gain"])["ops"]
                    C += [local_ops(bo, ctrls, rng) for _ in range(1000)]
                P = M.predict(m, norm, [(seed, g, ops, None) for ops in C]) - pb + np.array([base[f] for f in M.FEATS])
                if len(R_ops) >= 4:  # residual correction from this work's own renders (GNN prior + trees)
                    from sklearn.ensemble import ExtraTreesRegressor
                    Xr = np.stack([M.bag_vec(g, o) for o in R_ops])
                    Pr = M.predict(m, norm, [(seed, g, o, None) for o in R_ops]) - pb + np.array([base[f] for f in M.FEATS])
                    et = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, random_state=0).fit(Xr, np.stack(R_y) - Pr)
                    P = P + et.predict(np.stack([M.bag_vec(g, o) for o in C]))
                ok = np.ones(len(C), bool)
                for c, lim in cons.items():
                    ok &= np.abs(P[:, FI[c]] - base[c]) <= lim
                score = np.where(ok, sign * (P[:, fi] - base[feat]), -np.inf)
                for i in np.argsort(-score)[:4]:
                    s, _ = D.render(w, C[i])
                    gn, okc = gain(s, base, feat, sign, cons)
                    log.append({"round": rd, "ops": C[i], "pred": round(float(score[i]), 4), "gain": round(gn, 4), "ok": okc})
                    R_ops.append(C[i]); R_y.append(np.array([s[f] for f in M.FEATS]))
            okl = [e for e in log if e["ok"]]
            rnd = [gain(r["sound"], base, feat, sign, cons) for r in out["random"]]
            rnd12 = [x for x, okc in rnd[:12] if okc]
            rndall = [x for x, okc in rnd if okc]
            out["targets"][name] = {"wm2_best": max((e["gain"] for e in okl), default=None),
                                    "wm2_round1_best": max((e["gain"] for e in okl if e["round"] == 0), default=None),
                                    "random12_best": max(rnd12, default=None), f"random{rbudget}_best": max(rndall, default=None), "log": log}
            print(seed, name, out["targets"][name]["wm2_best"], out["targets"][name]["random12_best"], out["targets"][name][f"random{rbudget}_best"], flush=True)
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main(model_dir, out, seeds, rbudget=189):
    m, norm = M.load_model(model_dir)
    rng = np.random.default_rng(5)
    res = json.load(open(out)) if os.path.exists(out) else {"works": {}}
    for s in seeds:
        if str(s) in res["works"]:
            continue
        res["works"][str(s)] = run_work(s, m, norm, rbudget, rng)
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]) if len(sys.argv) > 4 else 189)
