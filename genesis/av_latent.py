"""Experimental temporal contrast on rendered signals. Never edits a work.

The two TinyNets share neither inputs nor weights. Only aligned local embedding
sequences interact. No metadata, positions, task text or event labels as inputs.
"""
import numpy as np

from .av_timing import _rms
from .nn import TinyNet

RADIUS = 8
REJECT = 2 * RADIUS + 1
CONTEXT = 5
ARCH = "genesis-av-local/0.1"


def features(frames, audio, fps=24, sr=22050):
    """Equal-duration local observations. Use one common origin, never stretch."""
    frames, audio = np.asarray(frames), np.asarray(audio)
    if (frames.ndim != 3 or not all(frames.shape[1:]) or audio.ndim not in (1, 2)
            or (audio.ndim == 2 and audio.shape[1] != 2)
            or not isinstance(fps, int) or not isinstance(sr, int) or fps <= 0 or sr < 4 * fps):
        raise ValueError("expected grayscale and mono/stereo with at least four samples per frame")
    n = min(len(frames), ((len(audio) + 1) * fps - 1) // sr)
    if n < 2 * RADIUS + CONTEXT + 12:
        raise ValueError("short observation")
    # Spatial brightness, contrast and change, pooled before building windows.
    f = frames[:n]
    level = f.mean((1, 2), dtype=float)
    power = np.einsum("ijk,ijk->i", f, f, dtype=float) / f[0].size
    motion = np.empty(n)
    motion[0] = 0
    block = max(1, 32768 // f[0].size)
    for i in range(1, n, block):
        j = min(n, i + block)
        delta = np.subtract(f[i:j], f[i-1:j-1], dtype=np.float32)
        motion[i:j] = np.abs(delta, out=delta).mean((1, 2))
    visual = np.column_stack([level, np.sqrt(np.maximum(0, power - level**2)), motion])
    sound = _rms(audio, 4*n, 4*fps, sr).reshape(n, 4)
    if not np.isfinite(visual).all():
        raise ValueError("non-finite frames")
    return visual, sound


def windows(x):
    # Shared scale within a feature channel over time, no batch statistics.
    z = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-7)
    patches = np.lib.stride_tricks.sliding_window_view(z, CONTEXT, axis=1)
    return np.ascontiguousarray(patches.reshape(len(z), patches.shape[1], -1))


def _unit(x):
    centered = x - x.mean(axis=-2, keepdims=True)
    norm = np.sqrt((centered**2).sum(axis=(-2, -1), keepdims=True) + 1e-8)
    return centered / norm, norm


def _back(direction, norm, grad):
    g = (grad - direction * (direction * grad).sum(axis=(-2, -1), keepdims=True)) / norm
    return g - g.mean(axis=-2, keepdims=True)


def _tower_grad(net, x, hidden, grad):
    a, h, g = (t.reshape(-1, t.shape[-1]) for t in (x, hidden, grad))
    dh = (g @ net.p["W2"]) * (1 - h**2)
    return dict(W1=dh.T @ a, b1=dh.sum(0), W2=g.T @ h, b2=g.sum(0))


class Pair:
    def __init__(self, seed=0):
        self.video = TinyNet(0, 4, hidden=16, seed=seed, dim=3 * CONTEXT)
        self.audio = TinyNet(0, 4, hidden=16, seed=seed + 1, dim=4 * CONTEXT)

    def forward(self, video, audio, targets=None, *, symbol_weight=0.):
        """Lag scores or joint loss and gradients for both encoders."""
        x = windows(video)[:, RADIUS:-RADIUS]
        y = windows(audio)
        hv, zv = self.video.forward(x)
        ha, za = self.audio.forward(y)
        v, vn = _unit(zv)
        # Every offset has the same amount of evidence; no circular padding.
        slices = np.lib.stride_tricks.sliding_window_view(za, v.shape[1], axis=1).swapaxes(2, 3)
        a, an = _unit(slices)
        scores = np.einsum("btd,bltd->bl", v, a)
        if targets is None:
            return scores
        # Within-work alternatives are hard negatives. Independent pairings
        # must favour the fixed null logit over all candidate offsets.
        logits = 24 * np.column_stack([scores, np.full(len(scores), .55)])
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        rows = np.arange(len(scores))
        loss = -np.log(prob[rows, targets]).mean()
        prob[rows, targets] -= 1
        g = (24 / len(scores)) * prob[:, :-1]
        dv = _back(v, vn, np.einsum("bl,bltd->btd", g, a))
        da = _back(a, an, g[:, :, None, None] * v[:, None])
        dy = np.zeros_like(za)
        for offset in range(REJECT):
            dy[:, offset:offset + v.shape[1]] += da[:, offset]
        if symbol_weight:
            # Auxiliary cross-modal prediction: audio is *absent* from this
            # prediction branch. For matched pairs only, supervise the four
            # visual logits with the dominant measured harmonic at that time.
            # Input index zero in each valid temporal patch is two frames
            # before its center. The target index already includes RADIUS.
            keep = np.flatnonzero(targets != REJECT)
            if not len(keep):
                raise ValueError("no matched pairs for harmonic prediction")
            pos = targets[keep, None] + CONTEXT//2 + np.arange(x.shape[1])
            codes = audio[keep[:, None], pos].argmax(axis=-1)
            z = zv[keep]
            z -= z.max(axis=2, keepdims=True)
            logp = z - np.log(np.exp(z).sum(axis=2, keepdims=True))
            one_hot = np.eye(4)[codes]
            weight = symbol_weight / codes.size
            loss -= weight * (logp * one_hot).sum()
            dv[keep] += weight * (np.exp(logp) - one_hot)
        return loss, _tower_grad(self.video, x, hv, dv), _tower_grad(self.audio, y, ha, dy)


def decide(scores, threshold=.72, margin=.10):
    """Conservative development operating point. Positive lag means sound later."""
    if scores.shape != (REJECT,) or not np.isfinite(scores).all():
        raise ValueError("invalid lag scores")
    best = int(scores.argmax())
    gap = scores[best] - np.partition(scores, -2)[-2]
    if best in (0, REJECT-1) or scores[best] < threshold or gap < margin:
        return None
    return best - RADIUS

