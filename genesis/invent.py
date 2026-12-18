"""TC-01 next step: inventing NEW generative laws, not recombining the seven built-in ones.

A law here is a small dynamical system  s' = s + dt * f(s, u)  (2-3 state variables, one control input u, one
output y = g(s)), written in a closed expression grammar and run by an interpreter (no generated code is executed).
Program search (random generation + mutation, MAP-Elites over behaviour descriptors) keeps laws that are
  * alive      — bounded, finite, not settling to a constant, not trivially periodic copies of u;
  * steerable  — the output responds measurably and consistently to the control input (an artist can drive it);
  * new        — far, in descriptor space, from every built-in law under the same drives and from each other.
Kept laws are emitted as LCE-01 modules (generated Python from the expression tree) so plans and the Table V2
runtime can execute them through the existing sandboxed module path (no second engine).
Measures are behavioural and technical; artistic value still needs human judgement.
"""
from __future__ import annotations

import json
import math
import random

import numpy as np

DT, N = 0.01, 600  # 6 s at 100 Hz control rate
OPS1 = ["sin", "tanh", "neg", "sq", "abs"]
# Candidate operator extensions (12-11): semantics the closed grammar cannot express exactly (a wrap, a sign, a bump,
# a threshold). Not part of the T3 grammar; the generator uses them only when GEN_OPS1 is extended for an experiment.
OPS1_EXT = ["frac", "sign", "gauss", "step"]
GEN_OPS1 = list(OPS1)
_OP1_FN = {"sin": np.sin, "tanh": np.tanh, "neg": np.negative, "sq": np.square, "abs": np.abs,
           "frac": lambda x: x - np.floor(x), "sign": np.sign, "gauss": lambda x: np.exp(-np.square(x)),
           "step": lambda x: (np.asarray(x) > 0).astype(float) if np.ndim(x) else float(x > 0)}
OPS2 = ["add", "sub", "mul", "max", "min"]
GEN_OPS2 = list(OPS2)  # binary ops used by rand_expr; same length/order as OPS2 => legacy RNG streams unchanged

# Operator set v5 (12-18, research branch rust-newops-2026-12-18; P2 class iii candidates, NOT adopted):
#   plog(x)   = log(1 + |x|)    protected log: compressive, unbounded, argument >= 1 by construction
#   pdiv(a,b) = a / (1 + |b|)   protected division: divisive normalisation / saturation, denominator >= 1
# Neither is exactly expressible in grammar v4 (RUST-NEWOPS.md §3). They are live only when OPSET >= 5; below that
# they are unknown ops exactly as before (ev raises KeyError, `renat law-sim` without --opset 5 aborts).
OPSET = 4  # 4 = legacy table (v2/v3/v4 differ only in the grammar check); 5 = legacy + plog/pdiv
OPS1_V5_NEW = ["plog"]
OPS2_V5_NEW = ["pdiv"]
_OP1_V5 = {"plog": lambda x: np.log1p(np.abs(x))}
_OP2_V5 = {"pdiv": lambda a, b: np.divide(a, 1.0 + np.abs(b))}


def rand_expr(rng: random.Random, nvars: int, depth: int = 3):
    if depth == 0 or rng.random() < 0.3:
        r = rng.random()
        if r < 0.55:
            return ("var", rng.randrange(nvars))
        if r < 0.8:
            return ("u",)
        return ("c", round(rng.uniform(-2, 2), 2))
    if rng.random() < 0.35:
        return (rng.choice(GEN_OPS1), rand_expr(rng, nvars, depth - 1))
    return (rng.choice(GEN_OPS2), rand_expr(rng, nvars, depth - 1), rand_expr(rng, nvars, depth - 1))


def ev(e, s, u):
    t = e[0]
    if t == "var":
        return s[e[1]]
    if t == "u":
        return u
    if t == "c":
        return e[1]
    if t in _OP1_FN:
        return _OP1_FN[t](ev(e[1], s, u))
    if OPSET >= 5 and t in _OP1_V5:
        return _OP1_V5[t](ev(e[1], s, u))
    a, b = ev(e[1], s, u), ev(e[2], s, u)
    if OPSET >= 5 and t in _OP2_V5:
        return _OP2_V5[t](a, b)
    return {"add": np.add, "sub": np.subtract, "mul": np.multiply, "max": np.maximum, "min": np.minimum}[t](a, b)


def to_py(e) -> str:
    t = e[0]
    if t == "var":
        return f"s[{e[1]}]"
    if t == "u":
        return "u"
    if t == "c":
        return repr(e[1])
    if t == "plog" and OPSET >= 5:
        return f"math.log1p(abs({to_py(e[1])}))"
    if t == "pdiv" and OPSET >= 5:
        return f"({to_py(e[1])} / (1.0 + abs({to_py(e[2])})))"
    if t in _OP1_FN:
        return {"sin": "math.sin({})", "tanh": "math.tanh({})", "neg": "(-{})", "sq": "({})**2", "abs": "abs({})",
                "frac": "_frac({})", "sign": "_sign({})", "gauss": "math.exp(-({})**2)", "step": "(1.0 if ({}) > 0 else 0.0)"}[t].format(to_py(e[1]))
    a, b = to_py(e[1]), to_py(e[2])
    return {"add": f"({a} + {b})", "sub": f"({a} - {b})", "mul": f"({a} * {b})", "max": f"max({a}, {b})", "min": f"min({a}, {b})"}[t]


def size(e) -> int:
    return 1 + sum(size(x) for x in e[1:] if isinstance(x, tuple))


BOUNDED = True  # v2 (12-11): f_i = A*tanh(expr) - c*s_i  =>  |s_i| <= A/c for all time (provably bounded)


def random_law(rng):
    n = rng.choice([2, 2, 3])
    if BOUNDED:
        f = [("sub", ("mul", ("c", round(rng.uniform(0.5, 3.0), 2)), ("tanh", rand_expr(rng, n))),
              ("mul", ("c", round(rng.uniform(0.2, 2.0), 2)), ("var", i))) for i in range(n)]
    else:  # v1: damping term only (many programs diverge on long horizons)
        f = [("sub", rand_expr(rng, n), ("mul", ("c", round(rng.uniform(0.2, 2.0), 2)), ("var", i))) for i in range(n)]
    return {"n": n, "f": f, "out": rand_expr(rng, n, 2), "scale": round(rng.choice([1.0, 3.0, 10.0]), 1)}


def mutate(law, rng):
    L = json.loads(json.dumps(law), object_hook=None)
    L = {"n": law["n"], "f": list(law["f"]), "out": law["out"], "scale": law["scale"]}
    k = rng.randrange(3)
    if k == 0:
        i = rng.randrange(L["n"])
        inner = ("mul", ("c", round(rng.uniform(0.5, 3.0), 2)), ("tanh", rand_expr(rng, L["n"]))) if BOUNDED else rand_expr(rng, L["n"])
        L["f"][i] = ("sub", inner, L["f"][i][2])
    elif k == 1:
        L["out"] = rand_expr(rng, L["n"], 2)
    else:
        L["scale"] = round(rng.choice([1.0, 3.0, 10.0, 30.0]), 1)
    return L


DRIVES = {"const": lambda t: np.full_like(t, 0.5), "ramp": lambda t: np.clip(t / 6.0, 0, 1),
          "step": lambda t: (t > 2.0).astype(float), "sine": lambda t: 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)}


def simulate(law, u):
    s = np.full(law["n"], 0.1) + 0.01 * np.arange(law["n"])
    y = np.empty(N)
    with np.errstate(all="ignore"):
        for k in range(N):
            d = np.array([ev(fi, s, u[k]) for fi in law["f"]], float) * law["scale"]
            s = s + DT * d
            if not np.all(np.isfinite(s)) or np.max(np.abs(s)) > 1e6:
                return None
            y[k] = ev(law["out"], s, u[k])
    return y if np.all(np.isfinite(y)) else None


def describe(ys: dict) -> np.ndarray | None:
    """Behaviour of one law under the four drives: oscillation, irregularity, memory, gain, nonlinearity, drift."""
    t = np.arange(N) * DT
    y0 = ys["const"]
    if y0 is None:
        return None
    tt = np.arange(N)
    y0d = y0[100:] - np.polyval(np.polyfit(tt[100:], y0[100:], 1), tt[100:])  # skip transient, remove drift
    z = (y0d - y0d.mean()) / (y0d.std() + 1e-12)
    sp = np.abs(np.fft.rfft(z)) ** 2
    sp = sp[1:] / (sp[1:].sum() + 1e-12)
    peak = float(np.argmax(sp) + 1) / (len(z) * DT)  # Hz
    ent = float(-(sp * np.log(sp + 1e-12)).sum() / np.log(len(sp)))
    ac = [float(np.mean(z[:-l] * z[l:])) for l in (5, 25, 100)] if y0d.std() > 1e-9 else [1.0, 1.0, 1.0]
    gain = float(np.corrcoef(ys["ramp"], DRIVES["ramp"](t))[0, 1]) if np.std(ys["ramp"]) > 1e-9 else 0.0
    step = ys["step"]
    resp = float((step[-100:].mean() - step[:150].mean()) / (np.ptp(step) + 1e-9))
    sine = ys["sine"]
    lin = float(np.max(np.abs(np.fft.rfft(sine - sine.mean()))[1:]) / (np.abs(np.fft.rfft(sine - sine.mean()))[1:].sum() + 1e-9))
    drift = float((y0[-100:].mean() - y0[:100].mean()) / (np.ptp(y0) + 1e-9))
    if y0d.std() <= 1e-9:
        peak, ent = 0.0, 0.0
    return np.array([min(peak, 5) / 5, ent, *ac, gain, resp, lin, drift])


_RUST = None


def _sim_all(law, t) -> dict:
    """All four drives at once; through rust/renat-core `law-sim` when built (parity 1e-12, ~60x faster)."""
    global _RUST
    if _RUST is None:
        from .sandbox import RUST_BIN
        _RUST = RUST_BIN if RUST_BIN.exists() else False
    if not _RUST:
        return {k: simulate(law, f(t)) for k, f in DRIVES.items()}
    p = _rust_proc()
    refs = []
    for k, f in DRIVES.items():  # register each fixed drive once per process and length (bridge v2)
        name = f"{k}/{len(t)}"
        if name not in _SENT:
            p.stdin.write(json.dumps({"set_u": name, "u": f(t).tolist()}) + "\n")
            p.stdin.flush()
            json.loads(p.stdout.readline())
            _SENT.add(name)
        refs.append(name)
    p.stdin.write(json.dumps({"law": law, "u_refs": refs}) + "\n")
    p.stdin.flush()
    out = json.loads(p.stdout.readline())["yh"]
    return {k: (None if o is None else np.frombuffer(bytes.fromhex(o), "<f8").copy()) for k, o in zip(DRIVES, out)}


_SENT: set = set()


_PROC = None


def _rust_proc():
    """One persistent `renat law-sim` process (streams JSONL); restarted if it died."""
    global _PROC
    import subprocess
    global _PROC_OPSET
    if _PROC is not None and _PROC.poll() is None and _PROC_OPSET != OPSET:  # opset changed: restart with the new table
        _PROC.stdin.close()
        _PROC.wait()
        _PROC = None
    if _PROC is None or _PROC.poll() is not None:
        _SENT.clear()
        argv = [str(_RUST), "law-sim"] + (["--opset", "5"] if OPSET >= 5 else [])  # legacy argv unchanged
        _PROC = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        _PROC_OPSET = OPSET
    return _PROC


_PROC_OPSET = None


LONG = 4  # stability horizon: a law must stay bounded for 4x the descriptor window under every drive


def stable_long(law) -> bool:
    t = np.arange(N * LONG) * DT
    ys = _sim_all(law, t)
    return all(v is not None and np.max(np.abs(v)) < 1e4 for v in ys.values())


def evaluate(law) -> dict | None:
    t = np.arange(N) * DT
    ys = _sim_all(law, t)
    if any(v is None for v in ys.values()):
        return None
    y = ys["const"]
    if np.std(y[200:]) < 1e-3 * (1 + abs(y.mean())):  # dead: settles to a constant
        return None
    # steerable: different drives must give measurably different outputs
    diff = np.mean([np.mean(np.abs(ys[a] - ys[b])) for a, b in (("const", "ramp"), ("const", "step"), ("ramp", "sine"))])
    steer = float(diff / (np.ptp(np.concatenate(list(ys.values()))) + 1e-9))
    if steer < 0.05:
        return None
    # not a pass-through: the output must carry dynamics the drive alone does not explain
    for k in ("ramp", "sine"):
        x = DRIVES[k](t)
        A = np.vstack([x, np.ones_like(x)]).T
        res = ys[k] - A @ np.linalg.lstsq(A, ys[k], rcond=None)[0]
        if np.var(res) < 0.2 * np.var(ys[k]):
            return None
    d = describe(ys)
    if d is None or not np.all(np.isfinite(d)) or not stable_long(law):  # 12-11: a law diverged in a 12 s Table render
        return None
    return {"desc": d, "steer": steer}


def diagnose(law) -> dict:
    """The same checks as evaluate(), reported one by one (first failing stage), for evaluation reports.
    accept == (evaluate(law) is not None) by construction (tested)."""
    t = np.arange(N) * DT
    ys = _sim_all(law, t)
    out = {"finite": all(v is not None for v in ys.values())}
    if not out["finite"]:
        return out | {"stage": "diverged", "accept": False}
    y = ys["const"]
    out["alive"] = bool(np.std(y[200:]) >= 1e-3 * (1 + abs(y.mean())))
    diff = np.mean([np.mean(np.abs(ys[a] - ys[b])) for a, b in (("const", "ramp"), ("const", "step"), ("ramp", "sine"))])
    out["steer"] = float(diff / (np.ptp(np.concatenate(list(ys.values()))) + 1e-9))
    pt = []
    for k in ("ramp", "sine"):
        x = DRIVES[k](t)
        A = np.vstack([x, np.ones_like(x)]).T
        res = ys[k] - A @ np.linalg.lstsq(A, ys[k], rcond=None)[0]
        pt.append(bool(np.var(res) < 0.2 * np.var(ys[k])))
    out["passthrough"] = any(pt)
    d = describe(ys)
    out["desc_ok"] = d is not None and bool(np.all(np.isfinite(d)))
    out["stable_long"] = stable_long(law)
    for stage, ok in (("dead", out["alive"]), ("not_steerable", out["steer"] >= 0.05), ("passthrough", not out["passthrough"]),
                      ("no_descriptor", out["desc_ok"]), ("unstable_long", out["stable_long"])):
        if not ok:
            return out | {"stage": stage, "accept": False}
    return out | {"stage": "accepted", "accept": True, "desc": d.tolist()}


def builtin_descriptors() -> dict:
    """The seven built-in laws under the same drives, through their own executor (reference for 'new')."""
    from .compile import compile_plan
    from .curriculum import _INPUT_SRC
    from .laws import LAW_SPECS
    from .world import execute
    out = {}
    for kind in ["resource_competition", "lotka_volterra", "wind_rotor", "damped_oscillator", "sir", "kuramoto", "gray_scott"]:
        spec = LAW_SPECS[kind]
        port = [o for o in spec["out"] if o not in ("phases", "field", "p_wind")][0]
        ys = {}
        for dn in DRIVES:
            shape = {"const": "const", "ramp": "ramp", "step": "step", "sine": "sine"}[dn]
            srcs, routes = [], []
            for inp in spec["in"]:
                _, br, pk = _INPUT_SRC[inp]
                s = {"id": f"s_{inp}", "shape": shape, "base": br[0], "peak": pk[1]}
                if shape in ("step", "ramp"):
                    s["t0"] = 2.0 if shape == "step" else 0.0
                if shape == "sine":
                    s["hz"] = 0.5
                srcs.append(s)
                routes.append([f"s_{inp}.out", f"L.{inp}"])
            plan = {"sources": srcs, "laws": [{"id": "L", "kind": kind}, {"id": "m", "kind": "linear_map"}],
                    "media": [{"id": "lt", "type": "light"}], "routes": routes + [[f"L.{port}", "m.in"], ["m.out", "lt.intensity"]]}
            res = execute(compile_plan(plan, seed=1, duration_s=6.0))
            x = np.asarray(res["outputs"][f"L.{port}"], float)
            ys[dn] = np.interp(np.linspace(0, len(x) - 1, N), np.arange(len(x)), x)
        out[kind] = describe(ys)
    return out


def describe_text(d, lang: int = 1) -> str:
    """Plain-language behaviour target from a descriptor vector (used as the prompt of law-invention tasks)."""
    peak, ent, a5, a25, a100, gain, resp, lin, drift = d
    f = "fast" if peak > 0.5 else "moderate" if peak > 0.15 else "slow"
    irr = "irregular, almost chaotic" if ent > 0.75 else "somewhat irregular" if ent > 0.4 else "regular"
    mem = "long memory" if a100 > 0.5 else "short memory" if a25 < 0.2 else "medium memory"
    g = "rises with the input" if gain > 0.3 else "falls as the input rises" if gain < -0.3 else "is only loosely tied to the input level"
    st = "settles higher after a step up" if resp > 0.3 else "settles lower after a step up" if resp < -0.3 else "barely shifts after a step"
    tone = "a clean single rhythm under a periodic push" if lin > 0.5 else "a rich, distorted response to a periodic push"
    dr = "drifts upward on its own" if drift > 0.3 else "drifts downward on its own" if drift < -0.3 else "has no strong drift"
    if lang == 1:
        return (f"Invent a control-rate law whose output moves at a {f} pace, {irr}, with {mem}; it {g}, {st}, gives {tone}, "
                f"and {dr}.")
    fk = {"fast": "빠르게", "moderate": "중간 속도로", "slow": "느리게"}[f]
    irk = {"irregular, almost chaotic": "불규칙하고 거의 혼돈적으로", "somewhat irregular": "약간 불규칙하게", "regular": "규칙적으로"}[irr]
    mk = {"long memory": "긴 기억", "short memory": "짧은 기억", "medium memory": "중간 기억"}[mem]
    gk = {"rises with the input": "입력이 커지면 함께 오르고", "falls as the input rises": "입력이 커지면 오히려 내려가고",
          "is only loosely tied to the input level": "입력 크기와는 느슨하게만 연결되고"}[g]
    return f"출력이 {fk} {irk} 움직이며 {mk}을 갖는 제어 법칙을 발명하라. {gk}, 주기적인 밀어줌에는 {'깨끗한 단일 리듬' if lin > 0.5 else '풍부하게 일그러진 반응'}을 보인다."


def search(budget: int, seed: int, grid: int = 6, log=lambda *_: None, keep_all: bool = False, init: list | None = None,
           prefilter=None) -> dict:
    """prefilter(law) -> bool (e.g. the int8 micro-scorer, genesis.micro): generated candidates it rejects are skipped
    without an oracle evaluation and do not count against the budget; seeds (init) are never filtered. None = the
    original search, unchanged."""
    rng = random.Random(seed)
    ref = builtin_descriptors()
    R = np.array(list(ref.values()))
    archive: dict[tuple, dict] = {}
    accepted: list[dict] = []
    skipped = 0
    for it in range(budget):
        if init and it < len(init):  # seeded search: given proposals are evaluated first and count against the budget
            law = init[it]
        else:
            while True:
                law = random_law(rng) if len(archive) < 8 or rng.random() < 0.3 else mutate(rng.choice(list(archive.values()))["law"], rng)
                if prefilter is None or prefilter(law) or skipped > 50 * budget:
                    break
                skipped += 1
        r = evaluate(law)
        if r is None:
            continue
        d = r["desc"]
        nov = float(np.min(np.linalg.norm(R - d, axis=1)))  # distance to the nearest built-in law
        cell = (min(grid - 1, int(d[0] * grid)), min(grid - 1, int(d[1] * grid)))  # dominant frequency x irregularity
        q = nov * min(1.0, r["steer"] * 4) / (1 + 0.02 * sum(size(f) for f in law["f"]))  # novel, steerable, simple
        if keep_all:
            accepted.append({"law": law, "desc": d.tolist(), "novelty": nov, "steer": r["steer"]})
        if cell not in archive or q > archive[cell]["quality"]:
            archive[cell] = {"law": law, "quality": q, "novelty": nov, "steer": r["steer"], "desc": d.tolist()}
        if (it + 1) % 200 == 0:
            log(json.dumps({"it": it + 1, "cells": len(archive)}))
    return {"seed": seed, "budget": budget, "builtin": {k: v.tolist() for k, v in ref.items()},
            "builtin_pairwise_min": float(min(np.linalg.norm(R[i] - R[j]) for i in range(len(R)) for j in range(i + 1, len(R)))),
            "archive": {f"{c[0]},{c[1]}": v for c, v in archive.items()}, "accepted": accepted if keep_all else None,
            "skipped": skipped}


def lce_module_source(law: dict, name: str) -> str:
    """Python for an LCE-01 module step (control-rate in -> out), generated from the expression tree."""
    fs = ",\n            ".join(to_py(f) for f in law["f"])
    return f'''"""Invented law {name} (genesis.invent): s' = s + dt*scale*f(s,u), y = g(s)."""
import math


def _frac(x):  # same as numpy x - floor(x) in genesis.invent
    return x - math.floor(x)


def _sign(x):  # same as numpy.sign: -1.0, 0.0 or 1.0
    return float((x > 0) - (x < 0))


class Law:
    def __init__(self):
        self.s = [0.1 + 0.01 * i for i in range({law["n"]})]

    def step(self, u, dt=0.01):
        s = self.s
        d = [
            {fs}
        ]
        self.s = [s[i] + dt * {law["scale"]} * d[i] for i in range({law["n"]})]
        s = self.s
        return {to_py(law["out"])}
'''
