"""A second medium for inverse design (VIS-INV-1): 2-D visual fields composed from a part library.
Same interface shape as genesis/compose for laws: parts with descriptors, composition c = (i, a, j, b, o, s),
run(c) -> measured 6-key category description. Deterministic (fixed seeds), no external data."""
import hashlib
import json
import math

import numpy as np

N = 64
yy, xx = np.mgrid[0:N, 0:N] / N
KEYS = ["density", "regularity", "orientation", "symmetry", "scale", "edges"]
VALS = {"density": ["sparse", "medium", "dense"], "regularity": ["irregular", "somewhat", "periodic"],
        "orientation": ["horizontal", "isotropic", "vertical"], "symmetry": ["none", "one", "both"],
        "scale": ["coarse", "medium", "fine"], "edges": ["soft", "medium", "hard"]}
OPS = ["a", "b", "add", "sub", "mul", "max"]
POST = ["none", "threshold", "mirror"]


def smooth_noise(seed, scale):
    r = np.random.default_rng(seed); k = max(2, int(scale)); g = r.random((k + 1, k + 1))
    u = xx * k; v = yy * k; i = u.astype(int); j = v.astype(int); fu = u - i; fv = v - j
    fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv)
    return (g[j, i] * (1 - fu) * (1 - fv) + g[j, i + 1] * fu * (1 - fv) + g[j + 1, i] * (1 - fu) * fv + g[j + 1, i + 1] * fu * fv)


def prim(p):
    k, a = p[0], p[1:]
    if k == "grating":
        f, th, ph = a; return 0.5 + 0.5 * np.sin(2 * math.pi * f * (xx * math.cos(th) + yy * math.sin(th)) + ph)
    if k == "radial":
        f, cx, cy = a; return 0.5 + 0.5 * np.cos(2 * math.pi * f * np.hypot(xx - cx, yy - cy))
    if k == "checker":
        f, th = a; u = xx * math.cos(th) + yy * math.sin(th); v = -xx * math.sin(th) + yy * math.cos(th)
        return 0.5 + 0.5 * np.sign(np.sin(2 * math.pi * f * u) * np.sin(2 * math.pi * f * v))
    if k == "noise":
        s, sc = a; return smooth_noise(int(s), sc)
    if k == "spots":
        f, th, r = a; u = xx * math.cos(th) + yy * math.sin(th); v = -xx * math.sin(th) + yy * math.cos(th)
        d = np.hypot((u * f) % 1 - 0.5, (v * f) % 1 - 0.5); return (d < r).astype(float)
    if k == "spiral":
        f, tw = a; ang = np.arctan2(yy - 0.5, xx - 0.5); return 0.5 + 0.5 * np.sin(tw * ang + 2 * math.pi * f * np.hypot(xx - 0.5, yy - 0.5))
    if k == "gauss":
        cx, cy, s = a; return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    raise ValueError(k)


def norm01(x):
    lo, hi = float(x.min()), float(x.max()); return (x - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(x)


def raw_measures(x):
    """6 raw numbers -> categories by fixed thresholds."""
    x = norm01(x); m = float(x.mean())
    z = x - m; F = np.abs(np.fft.fft2(z)) ** 2; F[0, 0] = 0
    fy = np.fft.fftfreq(N)[:, None] * np.ones((1, N)); fx = np.ones((N, 1)) * np.fft.fftfreq(N)[None, :]
    tot = F.sum() + 1e-12
    ori = float((F * fx ** 2).sum() / ((F * (fx ** 2 + fy ** 2)).sum() + 1e-12))  # 1: varies along x (vertical stripes)
    rad = float((F * np.hypot(fx, fy)).sum() / tot)
    ac = np.real(np.fft.ifft2(F)); ac = ac / (ac[0, 0] + 1e-12); fr = np.hypot(fx, fy) * N
    reg = float(ac[(fr >= 3)].max()) if tot > 1e-9 else 0.0
    sx = float(np.corrcoef(x.ravel(), x[:, ::-1].ravel())[0, 1]) if z.std() > 1e-9 else 1.0
    sy = float(np.corrcoef(x.ravel(), x[::-1, :].ravel())[0, 1]) if z.std() > 1e-9 else 1.0
    hard = float(np.mean(np.abs(x - 0.5) > 0.4))
    return [m, reg, ori, (sx > 0.9) + (sy > 0.9), rad, hard]


def categories(r):
    m, reg, ori, sym, rad, hard = r
    return {"density": "sparse" if m < 0.3 else "medium" if m < 0.6 else "dense",
            "regularity": "periodic" if reg > 0.6 else "somewhat" if reg > 0.3 else "irregular",
            "orientation": "vertical" if ori > 0.7 else "horizontal" if ori < 0.3 else "isotropic",
            "symmetry": ["none", "one", "both"][int(sym)],
            "scale": "fine" if rad > 0.12 else "medium" if rad > 0.05 else "coarse",
            "edges": "hard" if hard > 0.6 else "medium" if hard > 0.3 else "soft"}


def make_parts(n=1000, seed=31):
    r = np.random.default_rng(seed); out = []
    kinds = ["grating", "radial", "checker", "noise", "spots", "spiral", "gauss"]
    while len(out) < n:
        k = kinds[len(out) % len(kinds)]
        if k == "grating": p = (k, float(r.uniform(1, 12)), float(r.uniform(0, math.pi)), float(r.uniform(0, 6.28)))
        elif k == "radial": p = (k, float(r.uniform(1, 10)), float(r.uniform(0, 1)), float(r.uniform(0, 1)))
        elif k == "checker": p = (k, float(r.uniform(1, 8)), float(r.uniform(0, math.pi / 2)))
        elif k == "noise": p = (k, int(r.integers(1 << 30)), float(r.uniform(2, 16)))
        elif k == "spots": p = (k, float(r.uniform(2, 10)), float(r.uniform(0, math.pi / 2)), float(r.uniform(0.1, 0.45)))
        elif k == "spiral": p = (k, float(r.uniform(1, 8)), float(r.integers(1, 7)))
        else: p = (k, float(r.uniform(0.1, 0.9)), float(r.uniform(0.1, 0.9)), float(r.uniform(0.05, 0.4)))
        out.append(tuple(round(v, 4) if isinstance(v, float) else v for v in p))
    return out


class Parts:
    def __init__(self, n=1000):
        self.laws = make_parts(n); self.img = [norm01(prim(p)) for p in self.laws]
        self.desc = np.array([raw_measures(x) for x in self.img], dtype=np.float64)


def compose(P, c):
    i, a, j, b, o, s = c
    A = P.img[i] if a == 0 else P.img[i].T
    B = P.img[j] if b == 0 else P.img[j].T
    x = {"a": A, "b": B, "add": A + B, "sub": A - B, "mul": A * B, "max": np.maximum(A, B)}[OPS[o]]
    if POST[s] == "threshold":
        x = (x > np.median(x)).astype(float)
    elif POST[s] == "mirror":
        x = 0.5 * (x + x[:, ::-1])
    return x


def run(P, c):
    x = compose(P, c)
    if float(x.max() - x.min()) < 1e-6:
        return "flat", None
    return "accepted", np.array(raw_measures(x))


def random_combo(P, rng):
    n = len(P.laws); return (rng.randrange(n), rng.randrange(2), rng.randrange(n), rng.randrange(2), rng.randrange(6), rng.randrange(3))


def key(c):
    return tuple(c[k] for k in KEYS)


def match(w, g):
    return sum(w[k] == g[k] for k in KEYS) / len(KEYS)


def cat_vec(c):
    v = np.zeros(18, np.float32)
    for q, k in enumerate(KEYS):
        v[3 * q + VALS[k].index(c[k])] = 1
    return v


def is_heldout(k):
    """by hash: ~1/8 of all combinations never enter training (the held-out test pool)."""
    return hashlib.sha256(json.dumps(list(k)).encode()).digest()[0] % 8 == 0
