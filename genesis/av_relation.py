"""Experimental shared temporal relation and interval predictor, CPU only.

Training gets pairs of streams. A latent search compares every admissible
interval with every admissible audio offset. Neither appears in the input.
At inference the interval can be selected from video alone, or checked against
intact audio. No editing, automatic application, or interaction with a server.
"""
import numpy as np

from .av_latent import RADIUS, REJECT, _tower_grad
from .nn import TinyNet

ARCH = "genesis-av-relation/0.1"
INTERVALS = 4


def orientation_frames(frames):
    """Opt-in for grayscale [0,1] scores whose semantics exclude contrast.

    Equalize contrast within each frame, without consulting sound or neighbouring frames.
    Never use this when exposure encodes the artwork. Decline low-information inputs
    instead of amplifying a nearly flat frame.
    """
    f = np.asarray(frames, dtype=float)
    if (f.ndim != 3 or not len(f) or min(f.shape[1:]) < 2
            or not np.isfinite(f).all() or np.min(f) < 0 or np.max(f) > 1):
        raise ValueError("expected unit-range grayscale video")
    deviation = f.std(axis=(1, 2), keepdims=True)
    if np.any(deviation < 1 / 255):
        raise ValueError("insufficient frame contrast")
    return (f - f.mean(axis=(1, 2), keepdims=True)) / deviation


def log_probs(x):
    z = x - x.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def clock_inputs(video):
    """Temporal variogram and scale normalization before any pair evaluation."""
    if (video.ndim != 3 or video.shape[-1] != 3 or video.shape[1] <= 2*RADIUS
            or not np.isfinite(video).all() or np.any(video < 0)):
        raise ValueError("expected nonnegative batched directional energies")
    z = video / np.maximum(video.mean((1, 2), keepdims=True), 1e-7) - 1
    n = z.shape[1]
    center = z[:, RADIUS:-RADIUS]
    differences = [np.zeros(len(video))]
    for d in range(1, INTERVALS + 2):
        earlier = z[:, RADIUS-d:n-RADIUS-d]
        differences.append(((center - earlier)**2).mean(axis=(1, 2)))
    energy = np.stack(differences, axis=1)
    energy = energy / np.maximum(energy.max(1, keepdims=True), 1e-7)
    slope = np.diff(energy, axis=1)
    info = np.stack([slope[:, :-1], slope[:, 1:], energy[:, 1:-1]], axis=2)
    return z, info


def observations(video):
    z, info = clock_inputs(video)
    center = z[:, RADIUS:-RADIUS]
    pairs = [np.concatenate([z[:, RADIUS-d:z.shape[1]-RADIUS-d], center], axis=-1)
             for d in range(1, INTERVALS+1)]
    return np.stack(pairs, axis=1), info


def targets(audio):
    if (audio.ndim != 3 or audio.shape[-1] != 4 or audio.shape[1] <= 2*RADIUS
            or not np.isfinite(audio).all() or np.any(audio.sum(-1) <= 0)):
        raise ValueError("expected complete batched harmonic features")
    # A categorical target from *measured* sound, in all possible alignments.
    y = np.eye(4)[audio.argmax(axis=-1)]
    return np.lib.stride_tricks.sliding_window_view(
        y, audio.shape[1] - 2*RADIUS, axis=1).swapaxes(2, 3)


def likelihood(logp, y):
    """Average log probability per frame for every interval and offset."""
    b, d, t, k = logp.shape
    if y.shape != (b, REJECT, t, k):
        raise ValueError("unaligned streams")
    return (logp.reshape(b, d, t*k) @ y.reshape(b, REJECT, t*k).swapaxes(1, 2)) / t


def marginal(logits, y, temperature):
    """Soft latent assignment; log(mean(exp)) avoids a candidate count bonus."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid temperature")
    b, d, t, k = logits.shape
    logp = log_probs(logits)
    scores = likelihood(logp, y)
    flat = scores.reshape(b, -1) / temperature
    log_q = log_probs(flat)
    q = np.exp(log_q).reshape(scores.shape)
    loss = temperature * (np.log(d*REJECT) - (flat[:, 0] - log_q[:, 0]).mean())
    desired = (q @ y.reshape(b, REJECT, t*k)).reshape(logp.shape)
    interval = q.sum(axis=-1)
    grad = (np.exp(logp) * interval[:, :, None, None] - desired) / (b*t)
    return loss, grad, interval


class Relation:
    def __init__(self, seed):
        self.symbol = TinyNet(4, 0, hidden=32, seed=seed, dim=6)
        self.clock = TinyNet(0, 1, hidden=8, seed=seed+1, dim=3)

    def step(self, video, audio):
        """Optimize symbol likelihood; distill detached interval posteriors."""
        x, c = observations(video)
        h, logits = self.symbol.forward(x)
        temp = max(.008, .08 - self.symbol.step*.001)
        loss, grad, posterior = marginal(logits, targets(audio), temp)
        gs = _tower_grad(self.symbol, x, h, grad)
        hc, gate = self.clock.forward(c)
        lp = log_probs(gate[:, :, 0])
        gate_loss = -(posterior * lp).sum(1).mean()
        gc = _tower_grad(self.clock, c, hc, (np.exp(lp) - posterior)[:, :, None]/len(x))
        if not np.isfinite(loss + gate_loss) or not all(
                np.isfinite(g).all() for g in [*gs.values(), *gc.values()]):
            raise ValueError("invalid update")
        self.symbol.adam_step(gs, lr=.008)
        self.clock.adam_step(gc, lr=.008)
        return float(loss), float(gate_loss)

    def predict(self, video):
        """Soft category scores by interval and a video-only interval score."""
        x, c = observations(video)
        return log_probs(self.symbol.forward(x)[1]), log_probs(self.clock.forward(c)[1][:, :, 0])

    def scores(self, video, audio):
        logp, _ = self.predict(video)
        return likelihood(logp, targets(audio)).max(axis=1)
