"""Budgeted acoustic queries for the latent interval model.

The callback receives only an index outside the gap. This is for synchronous
material with the known training vocabulary. A high visual score cannot by
itself establish that arbitrary sound follows the same law.
"""
from typing import NamedTuple

import numpy as np

from .av_relation import INTERVALS, RADIUS, clock_inputs, log_probs


class Decision(NamedTuple):
    # Candidate remains available for development diagnostics on abstention.
    candidate: np.ndarray
    interval: int
    confidence: float
    reads: tuple
    status: str

    @property
    def accepted(self):
        return self.status in ("video", "checked")


def render_pairs(sequence, indices, d):
    return np.column_stack([sequence[indices-d], sequence[indices]])


def information(p, conditional):
    """Conditional mutual information between a packet and a latent interval."""
    mix = np.einsum("d,dtk->tk", p, conditional)
    divergence = np.log(np.maximum(conditional, 1e-30)) - np.log(np.maximum(mix, 1e-30))
    return np.einsum("d,dtk,dtk->t", p, conditional, divergence)


def select(model, video, mask, read=None, *, budget=3, threshold=.8,
           strategy="information", seed=0):
    """Predict missing symbols. Accept only under the declared confidence rule."""
    if (video.ndim != 2 or mask.dtype != bool or mask.shape != (len(video),)
            or not mask.any() or mask[:RADIUS].any() or mask[-RADIUS:].any()
            or not isinstance(budget, int) or not 0 <= budget <= 16
            or not 0 <= threshold <= 1 or strategy not in ("information", "random")):
        raise ValueError("invalid observation request")
    z, c = clock_inputs(video[None])
    z = z[0]
    prior = log_probs(model.clock.forward(c[0])[1][:, 0])
    posterior = np.exp(prior)
    reads, conflict = [], False
    if read is not None and budget and posterior.max() < threshold:
        available = np.flatnonzero(~mask[RADIUS:-RADIUS]) + RADIUS
        if len(available):
            x = np.stack([render_pairs(z, available, d) for d in range(1, INTERVALS+1)])
            likelihood = log_probs(model.symbol.forward(x)[1])
            conditional = np.exp(likelihood)
            remaining = np.ones(len(available), bool)
            rng = np.random.default_rng(seed) if strategy == "random" else None
            for _ in range(min(len(available), budget)):
                if rng is None:
                    gain = information(posterior, conditional)
                    gain[~remaining] = -np.inf
                    j = int(gain.argmax())
                    if gain[j] < 1e-6:
                        break
                else:
                    j = int(rng.choice(np.flatnonzero(remaining)))
                remaining[j] = False
                i = int(available[j])
                reads.append(i)
                value = read(i)
                if value is None:
                    continue
                if not isinstance(value, (int, np.integer)) or not 0 <= value < 4:
                    raise ValueError("invalid acoustic symbol")
                if conditional[:, j, value].max() < .05:
                    conflict = True
                    break
                prior = log_probs(prior + likelihood[:, j, value])
                posterior = np.exp(prior)
                if posterior.max() >= threshold:
                    break
    choice = int(posterior.argmax()) + 1
    x = render_pairs(z, np.flatnonzero(mask), choice)
    result = model.symbol.forward(x)[1].argmax(-1)
    status = "checked" if reads else "video"
    if conflict or posterior.max() < threshold:
        status = "conflict" if conflict else "uncertain"
    return Decision(result, choice, float(posterior.max()), tuple(reads), status)


class Check(NamedTuple):
    symbols: np.ndarray | None
    intervals: tuple
    reads: tuple
    reason: str


def _possibilities(model, video, mask, include_edges):
    if include_edges:
        # Synchrony is given in this task. A causal relation needs only its
        # longest lookback. Removing the offset search guards opens additional
        # witnesses, without reading more images or revealing any masked sound.
        z, c = clock_inputs(video[None])
        clock = log_probs(model.clock.forward(c)[1][:, :, 0])
        start = INTERVALS
        idx = np.arange(start, len(video))
        x = np.stack([render_pairs(z[0], idx, d) for d in range(1, INTERVALS+1)])
        symbols = model.symbol.forward(x)[1].argmax(-1)
        missing = mask[start:]
    else:
        lp, clock = model.predict(video[None])
        symbols = lp[0].argmax(-1)
        start = RADIUS
        missing = mask[RADIUS:-RADIUS]
    return symbols, clock, missing, start


def verify_all(model, video, mask, read_many):
    """A single compact batch when all synchronous audio is locally available."""
    if (video.ndim != 2 or mask.dtype != bool or mask.shape != (len(video),)
            or not mask.any() or mask[:RADIUS].any() or mask[-RADIUS:].any()):
        raise ValueError("invalid verification settings")
    symbols, _, missing, start = _possibilities(model, video, mask, True)
    idx = np.flatnonzero(~missing)
    seen = idx + start
    reads = tuple(seen.tolist())
    heard = read_many(seen)
    if heard is None:
        return Check(None, (), reads, "unusable")
    if (heard.shape != seen.shape or heard.dtype.kind not in "iu"
            or np.any(heard < 0) or np.any(heard >= 4)):
        raise ValueError("invalid acoustic evidence")
    matches = (symbols[:, idx] == heard).all(axis=1)
    intervals = tuple((np.flatnonzero(matches)+1).tolist())
    if not intervals:
        return Check(None, intervals, reads, "contradicted")
    outputs = symbols[matches][:, missing]
    if np.all(heard == heard[0]) or not np.all(outputs == outputs[0]):
        return Check(None, intervals, reads, "ambiguous")
    return Check(outputs[0].copy(), intervals, reads, "verified")


def verify(model, video, mask, read, *, budget=6, minimum=4, strategy="diverse", seed=0, include_edges=False):
    """Check a proposed mapping even when the learned visual clock is certain.

    Hypotheses remain possible until measured sound contradicts them. Only
    emit if the surviving hypotheses agree on *every* missing symbol. Once
    they agree, use the remaining budget to test dispersed, different sounds.
    This check is conditional on the same four-symbol vocabulary and a stable
    clock throughout the clip. It cannot certify arbitrary creative material.
    """
    if (video.ndim != 2 or mask.dtype != bool or mask.shape != (len(video),)
            or not mask.any() or mask[:RADIUS].any() or mask[-RADIUS:].any()
            or not isinstance(budget, int) or not isinstance(minimum, int)
            or not 1 <= minimum <= budget <= 32 or strategy not in ("diverse", "random")):
        raise ValueError("invalid verification settings")
    symbols, clock, missing, start = _possibilities(model, video, mask, include_edges)
    eligible = np.flatnonzero(~missing)
    alive = np.ones(len(symbols), bool)
    used = np.zeros(len(missing), bool)
    measured = set()
    rng = np.random.default_rng(seed) if strategy == "random" else None
    history = []

    def finish(reason, output=None):
        return Check(output, tuple((np.flatnonzero(alive)+1).tolist()), tuple(history), reason)

    for _ in range(min(budget, len(eligible))):
        available = eligible[~used[eligible]]
        current = symbols[alive]
        if rng is not None:
            j = int(rng.choice(available))
        else:
            # No class may be eliminated just by an overconfident prior.
            p = np.exp(log_probs(clock[0, alive]))*.5 + .5/len(current)
            predictions = np.eye(4)[current[:, available]]
            gain = information(p, predictions)
            if history:
                distance = np.min(np.abs(available[:, None]+start-np.array(history)), axis=1)
                spread = np.minimum(1., distance/INTERVALS)
            else:
                spread = np.ones(len(available))
            novelty = 1-np.einsum("d,dt->t", p, np.isin(current[:, available], list(measured)))
            # Break equal-information ties by spread and symbol diversity.
            j = int(available[np.argmax(gain + .01*spread + .005*novelty)])
        used[j] = True
        history.append(j+start)
        k = read(history[-1])
        if k is None:
            return finish("unusable")
        if not isinstance(k, (int, np.integer)) or not 0 <= k < 4:
            raise ValueError("invalid acoustic symbol")
        measured.add(k)
        alive &= symbols[:, j] == k
        if not alive.any():
            return finish("contradicted")
        outputs = symbols[alive][:, missing]
        if len(history) >= minimum and len(measured) >= 2 and np.all(outputs == outputs[0]):
            return finish("verified", outputs[0].copy())
    return finish("ambiguous")
