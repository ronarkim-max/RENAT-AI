"""DIFF-1: reverse design of continuous Faust parameters — gradient (Faust -> JAX) vs gradient-free search vs a
discrete+continuous hybrid, at equal wall-clock budget per target. Loss: multi-resolution log-magnitude STFT.
  /home/claude/venv-diff/bin/python scripts/diff/diff1.py <out.json> [--budget 4] [--targets 20]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faust_jax import Program  # noqa: E402

HDR = 'import("stdfaust.lib");\n'
# (name, dsp, {param: (lo, hi, log?)}) — ranges for the TARGET sampling (inside the slider ranges)
PROGS = [
    ("saw_resonlp", 'cut=hslider("cut",1000,50,10000,1); q=hslider("q",2,0.5,20,0.01); f0=hslider("f0",110,30,1000,0.1);\n'
                    'process = os.sawtooth(f0) : fi.resonlp(cut,q,0.5) <: _,_;',
     {"cut": (200, 6000, True), "q": (0.7, 12, True), "f0": (60, 600, True)}),
    ("fm", 'f0=hslider("f0",200,30,1000,0.1); ratio=hslider("ratio",2,0.25,6,0.001); idx=hslider("idx",1,0,8,0.001);\n'
           'process = os.osc(f0 + idx*f0*os.osc(f0*ratio))*0.5 <: _,_;',
     {"f0": (80, 600, True), "ratio": (0.5, 4, True), "idx": (0.2, 5, False)}),
    ("noise_bp", 'fc=hslider("fc",1000,50,10000,1); q=hslider("q",4,0.5,60,0.01);\n'
                 'process = no.noise : fi.resonbp(fc,q,1) <: _,_;',
     {"fc": (150, 6000, True), "q": (1, 40, True)}),
    ("saw_lp_drive", 'cut=hslider("cut",1000,50,10000,1); drive=hslider("drive",0.3,0,1,0.001); f0=hslider("f0",110,30,1000,0.1);\n'
                     'process = os.sawtooth(f0) : fi.lowpass(2,cut) : ef.cubicnl(drive,0)*0.7 <: _,_;',
     {"cut": (200, 6000, True), "drive": (0.05, 0.95, False), "f0": (60, 600, True)}),
    ("am_decay", 'f0=hslider("f0",300,30,2000,0.1); rate=hslider("rate",4,0.5,20,0.01); dec=hslider("dec",0.2,0.01,1,0.001);\n'
                 'process = os.osc(f0) * en.ar(0.002, dec, os.lf_squarewavepos(rate)) <: _,_;',
     {"f0": (100, 1500, True), "rate": (1, 12, True), "dec": (0.03, 0.6, True)}),
]


def mrstft(y):
    y = y[0]
    out = []
    for n in (256, 512, 1024):
        hop = n // 4
        fr = jnp.stack([y[i:i + n] for i in range(0, y.shape[0] - n, hop)])
        S = jnp.abs(jnp.fft.rfft(fr * jnp.hanning(n), axis=-1))
        out.append(jnp.log(S + 1e-4))
    return out


def sloss(a, b):
    return sum(jnp.mean(jnp.abs(x - y)) for x, y in zip(a, b)) / 3


def to_u(spec, k, v):  # search space: log or linear position in the TARGET range, mapped to [0, 1]
    lo, hi, lg = spec[k]
    return (math.log(v / lo) / math.log(hi / lo)) if lg else (v - lo) / (hi - lo)


def from_u(spec, k, u):
    lo, hi, lg = spec[k]
    u = jnp.clip(u, 0.0, 1.0)
    return lo * (hi / lo) ** u if lg else lo + u * (hi - lo)


def run(out, budget=4.0, ntar=20, seed=0):
    rng = np.random.default_rng(seed)
    res = {"budget_s": budget, "programs": {}}
    for name, dsp, spec in PROGS:
        P = Program(HDR + dsp)
        keys = list(spec)

        def render_u(u):
            return P.render({k: from_u(spec, k, u[i]) for i, k in enumerate(keys)})
        feats = jax.jit(lambda u: mrstft(render_u(u)))
        lossf = jax.jit(lambda u, T: sloss(mrstft(render_u(u)), T))
        vg = jax.jit(jax.value_and_grad(lambda u, T: sloss(mrstft(render_u(u)), T)))
        bl = jax.jit(jax.vmap(lambda u, T: sloss(mrstft(render_u(u)), T), in_axes=(0, None)))
        t0 = time.time(); _ = vg(jnp.full(len(keys), 0.5), feats(jnp.full(len(keys), 0.5))); _ = bl(jnp.full((16, len(keys)), 0.5), feats(jnp.full(len(keys), 0.5)))
        compile_s = time.time() - t0
        rows = []
        for ti in range(ntar):
            ut = rng.uniform(0.05, 0.95, len(keys)); T = feats(jnp.array(ut))
            r = {"target_u": ut.tolist()}
            # A: gradient (Adam) multi-start until budget
            t0 = time.time(); best = (1e9, None); starts = 0
            while time.time() - t0 < budget:
                u = jnp.array(rng.uniform(0, 1, len(keys))); opt = optax.adam(0.03); st = opt.init(u); starts += 1
                for _ in range(60):
                    l, g = vg(u, T); upd, st = opt.update(g, st); u = jnp.clip(optax.apply_updates(u, upd), 0, 1)
                    if time.time() - t0 > budget:
                        break
                l = float(lossf(u, T))
                if l < best[0]:
                    best = (l, np.array(u))
            r["grad"] = {"loss": best[0], "u": best[1].tolist(), "starts": starts}
            # B: random search (batched forward) until budget
            t0 = time.time(); best = (1e9, None); n = 0
            while time.time() - t0 < budget:
                U = rng.uniform(0, 1, (16, len(keys))); L = np.array(bl(jnp.array(U), T)); n += 16
                i = int(L.argmin())
                if L[i] < best[0]:
                    best = (float(L[i]), U[i])
            r["random"] = {"loss": best[0], "u": best[1].tolist(), "evals": n}
            # C: CMA-ES (gradient-free) until budget
            import cma
            t0 = time.time(); es = cma.CMAEvolutionStrategy(rng.uniform(0.2, 0.8, len(keys)).tolist(), 0.3, {"bounds": [0, 1], "popsize": 16, "verbose": -9, "seed": int(rng.integers(1e6))})
            n = 0
            while time.time() - t0 < budget and not es.stop():
                X = es.ask(); L = np.array(bl(jnp.array(np.array(X)), T)); es.tell(X, L.tolist()); n += 16
            r["cma"] = {"loss": float(es.result.fbest), "u": list(map(float, es.result.xbest)), "evals": n}
            # D: hybrid — random screening for 25% of the budget, then Adam from the best 2
            t0 = time.time(); cand = []
            while time.time() - t0 < 0.25 * budget:
                U = rng.uniform(0, 1, (16, len(keys))); L = np.array(bl(jnp.array(U), T)); cand += list(zip(L.tolist(), U))
            cand.sort(key=lambda z: z[0]); best = (cand[0][0], cand[0][1])
            t1 = time.time(); per = (budget - (t1 - t0)) / 2
            for j, (_, u0) in enumerate(cand[:2]):
                u = jnp.array(u0); opt = optax.adam(0.02); st = opt.init(u)
                while time.time() - t1 < per * (j + 1):
                    l, g = vg(u, T); upd, st = opt.update(g, st); u = jnp.clip(optax.apply_updates(u, upd), 0, 1)
                l = float(lossf(u, T))
                if l < best[0]:
                    best = (l, np.array(u))
            r["hybrid"] = {"loss": best[0], "u": np.array(best[1]).tolist()}
            for m in ("grad", "random", "cma", "hybrid"):
                err = [abs(math.log(max(1e-9, float(from_u(spec, k, r[m]["u"][i]))) / float(from_u(spec, k, ut[i])))) if spec[k][2]
                       else abs(r[m]["u"][i] - ut[i]) for i, k in enumerate(keys)]
                r[m]["max_err"] = max(err)
                r[m]["ok"] = bool(max(err) < 0.05)
            rows.append(r)
            print(name, ti, {m: (round(r[m]["loss"], 3), r[m]["ok"]) for m in ("grad", "random", "cma", "hybrid")}, flush=True)
        res["programs"][name] = {"params": keys, "compile_s": round(compile_s, 2), "rows": rows,
                                 "solved": {m: sum(r[m]["ok"] for r in rows) for m in ("grad", "random", "cma", "hybrid")}}
        Path(out).write_text(json.dumps(res, indent=1))
    tot = {m: sum(p["solved"][m] for p in res["programs"].values()) for m in ("grad", "random", "cma", "hybrid")}
    res["total_solved"] = tot; res["n"] = ntar * len(PROGS)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"total_solved": tot, "n": res["n"]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--targets", type=int, default=20); a = ap.parse_args()
    run(a.out, a.budget, a.targets)
