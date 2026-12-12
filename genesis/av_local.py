"""Short-window matching and a learned mask for changing sound sources.

No fixed pitch, score, shape ID, label or separated audio at inference. A shared
network scores both panels against the same mixed time-frequency location.
"""
import numpy as np

from . import av_separate as base
from .av_latent import _tower_grad
from .nn import TinyNet

ARCH = "genesis-av-local-band/0.1"
BINS = 48
WIDTH = 22
ROLES = ("masker",)


def activity(panels, length, sr=48000, fps=24):
    """Estimate a relative visual amplitude from luminous area at each time.

    A frame is available at its presentation time, then held. Include its
    neighbors for the learner to handle finite exposure and audio smoothing.
    """
    p = np.asarray(panels)
    if (p.ndim != 4 or p.shape[0] != 2 or p.shape[1] < 6 or min(p.shape[2:]) < 4
            or not isinstance(fps, int) or not isinstance(sr, int) or sr < fps*4 or fps < 1
            or abs(len(p[0])*sr-length*fps) >= sr):
        raise ValueError("expected two synchronized grayscale panels")
    y = p.mean((2, 3), dtype=float)
    if not np.isfinite(y).all() or y.min() < 0:
        raise ValueError("expected nonnegative finite pixels")
    v = np.sqrt(y)
    v -= np.min(v, axis=1, keepdims=True)
    v /= np.maximum(v.max(axis=1, keepdims=True), 1e-9)
    centers = np.arange((length+base.HOP-1)//base.HOP+1)*base.HOP*fps
    t = centers//sr
    idx = np.clip(t[:, None]+[-1, 0, 1], 0, v.shape[1]-1)
    return v[:, idx], ((centers % sr)/sr)


def visual_mask(history):
    power = history[:, :, 1]**2
    return (power[0]+1e-6)/(power.sum(0)+2e-6)


def _sum(x, radius):
    if radius is None:
        return x.sum(axis=-2, keepdims=True)
    c = np.cumsum(x, axis=-2)
    c = np.concatenate([np.zeros_like(c[..., :1, :]), c], axis=-2)
    t = np.arange(x.shape[-2])
    return c[..., np.minimum(t+radius+1, len(t)), :] - c[..., np.maximum(t-radius, 0), :]


def _match(v, a, radius):
    # Uncentered similarity and the share of a frequency's energy that
    # coincides with this panel rather than the simultaneous competitor.
    aa = _sum(a*a, radius)
    vv = _sum(v*v, radius)
    cross = _sum(v*a, radius)
    cosine = np.clip(cross/np.sqrt(np.maximum(vv*aa, 0)+1e-10), 0, 1)
    credit = (v*v+1e-6)/((v*v).sum(0, keepdims=True)+2e-6)
    share = _sum(credit*(a*a), radius)/(aa+1e-8)
    return [cosine, cosine[::-1], share, share[::-1]]


def features(spec, history, phase, sr=48000, *, mode="local", bins=BINS):
    if mode not in ("global", "local") or not 1 <= bins <= spec.shape[1]:
        raise ValueError("invalid mask inputs")
    magnitude = np.abs(spec)
    energy = (magnitude*magnitude).sum(0)
    indices = np.argsort(energy, kind="stable")[-bins:]
    m = magnitude[:, indices]
    a = m/np.maximum(m.max(0, keepdims=True), 1e-12)
    v = history[:, :, 1, None]
    whole = _match(v, a, None)
    columns = []
    for k in range(3):
        column = history[:, :, k, None]
        columns.extend([column, column[::-1]])
    columns.extend([phase[:, None], a,
                    m/np.maximum(magnitude.max(1, keepdims=True), 1e-12),
                    m/np.maximum(magnitude.max(), 1e-12)])
    columns.extend(whole)
    for seconds in (.125, .375):
        radius = max(1, round(seconds*sr/base.HOP))
        columns.extend(_match(v, a, radius) if mode == "local" else whole)
    x = np.stack(np.broadcast_arrays(*columns), axis=-1)
    return indices, x, float(energy[indices].sum()/max(energy.sum(), 1e-12))


def embed(panels, mix, *, sr=48000, fps=24, mode="local", bins=BINS):
    spec = base.stft(mix)
    history, phase = activity(panels, len(mix), sr, fps)
    idx, x, mass = features(spec, history, phase, sr, mode=mode, bins=bins)
    return spec, history, idx, x, mass


def combine(spec, history, idx, predicted):
    mask = np.broadcast_to(visual_mask(history)[:, None], spec.shape).copy()
    mask[:, idx] = predicted
    return mask


class Local:
    def __init__(self, seed=0):
        self.masker = TinyNet(0, 1, hidden=24, seed=seed, dim=WIDTH)

    def forward(self, x, target=None):
        """Source-first features with any number of observation axes."""
        h, z = self.masker.forward(x)
        logits = z[0, ..., 0]-z[1, ..., 0]
        m = base.sigmoid(logits)
        if target is None:
            return m
        loss = np.mean(target*np.logaddexp(0, -logits)+(1-target)*np.logaddexp(0, logits))
        delta = (m-target)/target.size
        return loss, _tower_grad(self.masker, x, h, np.stack([delta, -delta])[..., None])

    def separate(self, panels, mix, *, sr=48000, fps=24, mode="local", bins=BINS):
        spec, history, idx, x, _ = embed(panels, mix, sr=sr, fps=fps, mode=mode, bins=bins)
        mask = combine(spec, history, idx, self.forward(x))
        return base.reconstruct(mix, spec, mask)
