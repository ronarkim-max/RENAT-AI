"""I1 shared learned primitive phi (research/genesis/inv-2026-12-18/PREREG-INVP.md §3, §5).

Families (human-chosen; recorded as `family` in var/inv/ops.jsonl):
  PL8   phi(x) = s * (a0 + a1*x + sum_j b_j*max(0, x - k_j)),  knots k_j = linspace(-3, 3, 8), theta = (a0, a1, b_1..b_8)
  POLY3 phi(x) = s * (c0 + c1*x + c2*x^2 + c3*x^3),            theta = (c0..c3)
  H     plog(x) = ln(1+|x|) and softsign pdiv(x, x) = x/(1+|x|)  (human-added v5 ops, rust-newops ef3cbe8, NOT merged)
  s = 1 / RMS(raw phi on GRID) (scale-free family: the gate weight carries the amplitude).

Insertion (fixed, not searched; S1 of the draft, PREREG §5.1): for a bounded-form law f_i = A*tanh(E_i) - c*s_i
  f_i -> A*tanh(E_i + g_i*phi(E_i)) - c*s_i   (i = 0..n-1); the output map `out` is unchanged
  gates g are law constants (start 0 = the start law exactly); phi's own parameters are frozen in reuse.
PL8 and POLY3 are expanded into executor ops {add, sub, mul, max, sq, c} only -> the unchanged Rust law-sim runs them,
and the expansion IS an exact construction in existing ops (expressivity grade E0 by construction; tests check it).
"""
import hashlib
import json
import math

import numpy as np

KNOTS = [round(float(k), 12) for k in np.linspace(-3.0, 3.0, 8)]
GRID = np.linspace(-4.0, 4.0, 256)
PRIOR = (-1.0, 1.0)  # each raw parameter ~ U(PRIOR) for random-phi draws (C1, X4)
FAMILIES = {"PL8": 10, "POLY3": 4}
GATE_SCALE = 0.5  # CMA coordinate x -> gate = GATE_SCALE * x
GATE_BOUNDS = (-3.0, 3.0)


# ---------------- numeric phi ----------------
def raw_eval(family, theta, x):
    x = np.asarray(x, float); t = np.asarray(theta, float)
    if family == "PL8":
        return t[0] + t[1] * x + sum(t[2 + j] * np.maximum(0.0, x - k) for j, k in enumerate(KNOTS))
    if family == "POLY3":
        return t[0] + t[1] * x + t[2] * x * x + t[3] * x * x * x
    raise KeyError(family)


def norm_scale(family, theta):
    r = float(np.sqrt(np.mean(raw_eval(family, theta, GRID) ** 2)))
    return 1.0 / r if r > 1e-9 else 0.0


def phi_eval(spec, x):
    """spec: {"family", "theta"} (normalised) or {"family": "H", "name": "plog"|"softsign"} or {"family": "ID"}."""
    x = np.asarray(x, float)
    f = spec["family"]
    if f == "H":
        return np.log1p(np.abs(x)) if spec["name"] == "plog" else x / (1.0 + np.abs(x))
    if f == "ID":
        return x
    return norm_scale(f, spec["theta"]) * raw_eval(f, spec["theta"], x)


def coeffs(spec):
    """Normalised coefficients used in the expansion (so expr and phi_eval agree exactly up to fp association)."""
    s = norm_scale(spec["family"], spec["theta"]); return [float(s * v) for v in spec["theta"]]


# ---------------- expansion into existing executor ops ----------------
def badd(terms):
    while len(terms) > 1:
        terms = [("add", terms[i], terms[i + 1]) if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


def phi_expr(spec, X):
    f = spec["family"]
    if f == "H":
        return ("plog", X) if spec["name"] == "plog" else ("pdiv", X, X)
    if f == "ID":
        return X
    c = coeffs(spec)
    if f == "PL8":
        terms = [("c", c[0]), ("mul", ("c", c[1]), X)]
        terms += [("mul", ("c", c[2 + j]), ("max", ("c", 0.0), ("sub", X, ("c", k)))) for j, k in enumerate(KNOTS)]
        return badd(terms)
    if f == "POLY3":
        return badd([("c", c[0]), ("mul", ("c", c[1]), X), ("mul", ("c", c[2]), ("sq", X)), ("mul", ("c", c[3]), ("mul", ("sq", X), X))])
    raise KeyError(f)


def wrap(law, spec, gates):
    """law: bounded-form law (tuples). gates: n floats (one per f_i). Returns a new law (out unchanged)."""
    f = []
    for i, fi in enumerate(law["f"]):
        assert fi[0] == "sub" and fi[1][0] == "mul" and fi[1][2][0] == "tanh", "not bounded form"
        E = fi[1][2][1]
        f.append(("sub", ("mul", fi[1][1], ("tanh", ("add", E, ("mul", ("c", float(gates[i])), phi_expr(spec, E))))), fi[2]))
    return {"n": law["n"], "f": f, "out": law["out"], "scale": law["scale"]}


# ---------------- identity / provenance helpers ----------------
def fingerprint(spec):
    return hashlib.sha256(np.ascontiguousarray(phi_eval(spec, GRID), dtype="<f8").tobytes()).hexdigest()


def def_sha(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mdl_bits(spec):
    """Fixed formula (PREREG §3.3): 16 bits per real parameter + 4 bits family id; H ops: 4 bits (named op)."""
    return 4 if spec["family"] in ("H", "ID") else 16 * len(spec["theta"]) + 4


def sample_prior(family, rng):
    return [float(rng.uniform(*PRIOR)) for _ in range(FAMILIES[family])]


def _np_rng(seed):
    return np.random.default_rng(seed)


def random_specs(family, n, seed):
    """C1 / X4 draws: same family, same parameter count, prior U(-1,1)^p; never fitted."""
    rng = _np_rng(seed); return [{"family": family, "theta": sample_prior(family, rng)} for _ in range(n)]


# ---------------- nearest known function (functional distance, PREREG §2.1) ----------------
def _known():
    from scipy import special
    sp = lambda x: np.logaddexp(0.0, x)  # noqa: E731  softplus
    return {
        "x": lambda x: x, "sin": np.sin, "cos": np.cos, "tanh": np.tanh, "arctan": np.arctan, "abs": np.abs,
        "sign": np.sign, "sq": np.square, "cube": lambda x: x ** 3, "exp_clip": lambda x: np.exp(np.clip(x, -30, 30)),
        "gauss": lambda x: np.exp(-x * x), "step": lambda x: (x > 0).astype(float), "frac": lambda x: x - np.floor(x),
        "relu": lambda x: np.maximum(0, x), "softplus": sp, "sigmoid": special.expit, "erf": special.erf,
        "arcsinh": np.arcsinh, "sqrt_abs": lambda x: np.sqrt(np.abs(x)), "cbrt": np.cbrt, "clip1": lambda x: np.clip(x, -1, 1),
        "plog(v5)": lambda x: np.log1p(np.abs(x)), "softsign=pdiv(x,x)(v5)": lambda x: x / (1 + np.abs(x)),
        "log1p_relu": lambda x: np.log1p(np.maximum(x, 0)), "sinc": np.sinc, "huber1": lambda x: np.where(np.abs(x) < 1, 0.5 * x * x, np.abs(x) - 0.5),
        "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))), "gelu": lambda x: x * special.ndtr(x),
        "silu": lambda x: x * special.expit(x), "softsat_abs": lambda x: np.abs(x) / (1 + np.abs(x)),
    }


KNOWN_NAMES = sorted(_known())


def known_list_sha():
    return hashlib.sha256(json.dumps(KNOWN_NAMES).encode()).hexdigest()


def _affine_rel_rms(y, f, sd):
    best = (math.inf, None)
    for b in (0.25, 0.5, 1.0, 2.0, 4.0, -0.25, -0.5, -1.0, -2.0, -4.0):
        for c in (-2.0, -1.0, 0.0, 1.0, 2.0):
            from scipy.optimize import minimize

            def r(p):
                with np.errstate(all="ignore"):
                    z = f(p[0] * GRID + p[1])
                if not np.all(np.isfinite(z)):
                    return 1e9
                A = np.stack([z, np.ones_like(z)], 1); coef = np.linalg.lstsq(A, y, rcond=None)[0]
                return float(np.sqrt(np.mean((A @ coef - y) ** 2)))
            res = minimize(r, [b, c], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
            if res.fun < best[0]:
                best = (res.fun, [float(res.x[0]), float(res.x[1])])
    return best[0] / sd, best[1]


def nearest_known(spec, coarse=False):
    """min over the known list of rel RMS of the best a*f(b*x+c)+d on GRID, and of the best cubic polynomial."""
    y = phi_eval(spec, GRID); sd = float(np.std(y))
    if sd < 1e-12:
        return {"name": "const", "rel_rms": 0.0}
    out = []
    P = np.vander(GRID, 4); c = np.linalg.lstsq(P, y, rcond=None)[0]
    out.append((float(np.sqrt(np.mean((P @ c - y) ** 2))) / sd, "poly<=3", None))
    for name, f in _known().items():
        rr, bc = _affine_rel_rms(y, f, sd)
        out.append((rr, name, bc))
        if coarse and rr < 1e-3:
            break
    out.sort(key=lambda t: t[0])
    rr, name, bc = out[0]
    return {"name": name, "rel_rms": round(float(rr), 6), "inner_bc": bc, "top3": [(n, round(float(r), 4)) for r, n, _ in out[:3]],
            "known_list_sha256": known_list_sha()}


# executable substitutes for X2 (must run on the unchanged executor: v3/legacy-table ops, affine-wrapped)
EXEC_KNOWN = {"x": lambda X: X, "tanh": lambda X: ("tanh", X), "sin": lambda X: ("sin", X), "sq": lambda X: ("sq", X),
              "abs": lambda X: ("abs", X), "relu": lambda X: ("max", ("c", 0.0), X), "clip1": lambda X: ("max", ("c", -1.0), ("min", ("c", 1.0), X)),
              "cube": lambda X: ("mul", ("sq", X), X), "gauss": lambda X: ("gauss", X), "sign": lambda X: ("sign", X)}


def nearest_exec(spec):
    """Nearest executable substitute (EXEC_KNOWN, affine a*f(b*x+c)+d, plus best cubic) -> a spec-like dict for X2."""
    y = phi_eval(spec, GRID); sd = float(np.std(y)) or 1.0; K = _known(); best = None
    P = np.vander(GRID, 4); c = np.linalg.lstsq(P, y, rcond=None)[0]
    best = (float(np.sqrt(np.mean((P @ c - y) ** 2))) / sd, {"family": "X2", "name": "poly<=3", "poly": [float(v) for v in c[::-1]]})
    numf = {"x": lambda x: x, "tanh": np.tanh, "sin": np.sin, "sq": np.square, "abs": np.abs, "relu": lambda x: np.maximum(0, x),
            "clip1": lambda x: np.clip(x, -1, 1), "cube": lambda x: x ** 3, "gauss": K["gauss"], "sign": np.sign}
    for name, f in numf.items():
        rr, bc = _affine_rel_rms(y, f, sd)
        z = f(bc[0] * GRID + bc[1]); A = np.stack([z, np.ones_like(z)], 1); ad = np.linalg.lstsq(A, y, rcond=None)[0]
        if rr < best[0]:
            best = (rr, {"family": "X2", "name": name, "b": bc[0], "c": bc[1], "a": float(ad[0]), "d": float(ad[1])})
    return best[1] | {"rel_rms": round(best[0], 6)}


def x2_eval(sub, x):
    x = np.asarray(x, float)
    if sub["name"] == "poly<=3":
        p = sub["poly"]; return p[0] + p[1] * x + p[2] * x * x + p[3] * x ** 3
    numf = {"x": lambda z: z, "tanh": np.tanh, "sin": np.sin, "sq": np.square, "abs": np.abs, "relu": lambda z: np.maximum(0, z),
            "clip1": lambda z: np.clip(z, -1, 1), "cube": lambda z: z ** 3, "gauss": lambda z: np.exp(-z * z), "sign": np.sign}
    return sub["a"] * numf[sub["name"]](sub["b"] * x + sub["c"]) + sub["d"]


def x2_expr(sub, X):
    if sub["name"] == "poly<=3":
        p = sub["poly"]
        return badd([("c", p[0]), ("mul", ("c", p[1]), X), ("mul", ("c", p[2]), ("sq", X)), ("mul", ("c", p[3]), ("mul", ("sq", X), X))])
    inner = ("add", ("mul", ("c", sub["b"]), X), ("c", sub["c"]))
    return ("add", ("mul", ("c", sub["a"]), EXEC_KNOWN[sub["name"]](inner)), ("c", sub["d"]))


def wrap_x2(law, sub, gates):
    f = []
    for i, fi in enumerate(law["f"]):
        E = fi[1][2][1]
        f.append(("sub", ("mul", fi[1][1], ("tanh", ("add", E, ("mul", ("c", float(gates[i])), x2_expr(sub, E))))), fi[2]))
    return {"n": law["n"], "f": f, "out": law["out"], "scale": law["scale"]}
