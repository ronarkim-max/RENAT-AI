"""SYN-3: the same multi-scale spectral distance as search.mss, computed faster, plus a cheap screening tier.
Profiling SYN-2 (5 targets x 40 CMA candidates): render 4.6 ms, mss 62.8 ms per candidate, so the distance, not
the synthesiser, was 93% of search cost.
  mss_exact(tgt, a): float32, scipy.fft, mid and side in one call, cached windows; it must agree with search.mss.
  mss_screen(tgt, a): one scale (1024), hop n/2, mid channel only; used only to rank candidates before the exact tier."""
import numpy as np
import scipy.fft as F

_WIN = {}
_TC = {"id": None, "S": {}}


def _frames(x, n, hop):
    k = 1 + (x.shape[-1] - n) // hop
    fr = np.lib.stride_tricks.as_strided(x, x.shape[:-1] + (k, n), x.strides[:-1] + (x.strides[-1] * hop, x.strides[-1]))
    w = _WIN.get(n)
    if w is None:
        w = _WIN[n] = np.hanning(n).astype(np.float32)
    return fr * w


def _spec(a, n, hop, side=True):
    a = np.asarray(a, dtype=np.float32); L, R = a[0], a[-1]
    x = np.stack([0.5 * (L + R), 0.5 * (L - R)]) if side else (0.5 * (L + R))[None]
    return np.abs(F.rfft(_frames(np.ascontiguousarray(x), n, hop), axis=-1))


def _tspec(t, key, fn):
    if _TC["id"] != id(t):
        _TC.update(id=id(t), S={})
    if key not in _TC["S"]:
        _TC["S"][key] = fn()
    return _TC["S"][key]


def _dist(A, B, w):
    eps = 1e-3 * max(float(A.max()), float(B.max()), 1e-6)
    return w * (float(np.mean(np.abs(np.log(A + eps) - np.log(B + eps)))) + float(np.linalg.norm(A - B) / (np.linalg.norm(A) + 1e-9)))


def mss_exact(t, a):
    if t is None or a is None:
        return 99.0
    d = 0.0
    for n in (256, 1024, 4096):
        T = _tspec(t, ("e", n), lambda: _spec(t, n, n // 4)); S = _spec(a, n, n // 4)
        for c, w in ((0, 1.0), (1, 0.5)):
            d += _dist(T[c], S[c], w)
    return d


def mss_screen(t, a):
    if t is None or a is None:
        return 99.0
    T = _tspec(t, ("s", 1024), lambda: _spec(t[:, ::2], 1024, 512, side=False)); S = _spec(a[:, ::2], 1024, 512, side=False)
    return _dist(T[0], S[0], 1.0)
