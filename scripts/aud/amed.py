"""A third medium (1-D sound/motion textures) with the SAME composition grammar as the law and visual media:
c = (i, a, j, b, o, s); a/b: time-reversed or not; o in a, b, add, sub, mul, max; s: none, threshold (sign), mirror (x + reversed).
Measured description: 6 keys x 3 values by fixed thresholds. Deterministic, no external data."""
import math
import numpy as np

N = 4096
t = np.arange(N) / N
KEYS = ["density", "regularity", "trend", "symmetry", "scale", "edges"]
VALS = {"density": ["sparse", "medium", "dense"], "regularity": ["periodic", "somewhat", "irregular"], "trend": ["falling", "flat", "rising"],
        "symmetry": ["none", "one", "both"], "scale": ["coarse", "medium", "fine"], "edges": ["soft", "medium", "hard"]}


def smooth_noise(seed, k):
    r = np.random.default_rng(seed); g = r.random(int(k) + 2); u = t * k; i = u.astype(int); f = u - i; f = f * f * (3 - 2 * f)
    return g[i] * (1 - f) + g[i + 1] * f


def prim(p):
    k, a = p[0], p[1:]
    if k == "sine":
        f, ph = a; return 0.5 + 0.5 * np.sin(2 * math.pi * f * t + ph)
    if k == "square":
        f, d = a; return ((t * f) % 1 < d).astype(float)
    if k == "saw":
        f, = a; return (t * f) % 1
    if k == "noise":
        s, sc = a; return smooth_noise(int(s), sc)
    if k == "pulse":
        f, w = a; return np.exp(-(((t * f) % 1) / w) ** 2)
    if k == "chirp":
        f0, f1 = a; return 0.5 + 0.5 * np.sin(2 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t))
    if k == "ramp":
        c, w = a; return 1 / (1 + np.exp(-(t - c) / w))
    raise ValueError(k)


def norm01(x):
    lo, hi = float(x.min()), float(x.max()); return (x - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(x)


def raw_measures(x):
    x = norm01(x); m = float(x.mean()); z = x - m; F = np.abs(np.fft.rfft(z)) ** 2; F[0] = 0; fr = np.fft.rfftfreq(N)
    tot = F.sum() + 1e-12; cen = float((F * fr).sum() / tot)
    ac = np.fft.irfft(F, n=N); ac = ac / (ac[0] + 1e-12); reg = float(ac[8:N // 2].max()) if tot > 1e-9 else 0.0
    sl = float(np.polyfit(t, x, 1)[0])
    sx = float(np.corrcoef(x, x[::-1])[0, 1]) if z.std() > 1e-9 else 1.0
    h = x[: N // 2]; sh = float(np.corrcoef(h, x[N // 2:])[0, 1]) if h.std() > 1e-9 and x[N // 2:].std() > 1e-9 else 1.0  # half-shift symmetry
    hard = float(np.mean(np.abs(x - 0.5) > 0.4))
    return [m, reg, sl, (sx > 0.9) + (sh > 0.9), cen, hard]


def categories(r):
    m, reg, sl, sym, cen, hard = r
    return {"density": "sparse" if m < 0.3 else "medium" if m < 0.6 else "dense",
            "regularity": "periodic" if reg > 0.93 else "somewhat" if reg > 0.78 else "irregular",  # thresholds set from a 3k pilot before any experiment
            "trend": "rising" if sl > 0.15 else "falling" if sl < -0.15 else "flat",
            "symmetry": ["none", "one", "both"][int(sym)],
            "scale": "fine" if cen > 0.025 else "medium" if cen > 0.012 else "coarse",
            "edges": "hard" if hard > 0.6 else "medium" if hard > 0.3 else "soft"}


def make_parts(n=1000, seed=41):
    r = np.random.default_rng(seed); out = []; kinds = ["sine", "square", "saw", "noise", "pulse", "chirp", "ramp"]
    while len(out) < n:
        k = kinds[len(out) % len(kinds)]
        if k == "sine": p = (k, float(r.uniform(1, 120)), float(r.uniform(0, 6.28)))
        elif k == "square": p = (k, float(r.uniform(1, 80)), float(r.uniform(0.1, 0.9)))
        elif k == "saw": p = (k, float(r.uniform(1, 80)))
        elif k == "noise": p = (k, int(r.integers(1 << 30)), float(r.uniform(4, 400)))
        elif k == "pulse": p = (k, float(r.uniform(2, 60)), float(r.uniform(0.02, 0.3)))
        elif k == "chirp": p = (k, float(r.uniform(1, 40)), float(r.uniform(1, 160)))
        else: p = (k, float(r.uniform(0.1, 0.9)), float(r.uniform(0.01, 0.3)))
        out.append(tuple(round(v, 4) if isinstance(v, float) else v for v in p))
    return out


class Parts:
    def __init__(self, n=1000):
        self.laws = make_parts(n); self.img = [norm01(prim(p)) for p in self.laws]
        self.desc = np.array([raw_measures(x) for x in self.img])


def compose(P, c):
    i, a, j, b, o, s = c
    A = P.img[i] if a == 0 else P.img[i][::-1]; B = P.img[j] if b == 0 else P.img[j][::-1]
    x = {0: A, 1: B, 2: A + B, 3: A - B, 4: A * B, 5: np.maximum(A, B)}[o]
    if s == 1:
        x = (x > np.median(x)).astype(float)
    elif s == 2:
        x = 0.5 * (x + x[::-1])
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
    import hashlib, json
    return hashlib.sha256(json.dumps(list(k)).encode()).digest()[0] % 8 == 0
