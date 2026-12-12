"""Multiple complete sound predictions, learned without head identities."""
from itertools import permutations
from typing import NamedTuple

import numpy as np

from .av_compose import PATHS, normalize, path_scores
from .av_latent import _tower_grad
from .av_relation import log_probs
from .nn import TinyNet

ARCH = "genesis-av-options/0.1"
PERMS = np.array(list(permutations(range(4))))


def retrieve(visual, heard):
    """Three acoustic symbols per question from the measured support only."""
    if (visual.ndim != 4 or visual.shape[1:] != (16, 2, 4)
            or heard.shape != (len(visual), 7, 4) or not len(visual)
            or not np.isfinite(visual).all() or not np.isfinite(heard).all()
            or np.any(visual < 0) or np.any(heard.max(axis=-1) < .6)):
        raise ValueError("bad observed signals")
    indices = PATHS[path_scores(normalize(visual)[0]).argmax(-1)]
    codes = heard.argmax(-1)[np.arange(len(visual))[:, None, None], indices]
    return np.eye(4)[codes].reshape(len(codes), 9, 12)


def assign(logits, targets, fixed=False):
    """Minimum total cross entropy under ONE head permutation per whole work."""
    b = len(logits)
    if (logits.shape != (b, 4, 9, 4) or targets.shape != (b, 4, 9)
            or targets.dtype.kind not in "iu" or np.any(targets >= 4) or np.any(targets < 0)):
        raise ValueError("bad response set")
    lp = log_probs(logits)
    y = np.eye(4)[targets]
    if not fixed:
        costs = -lp.reshape(b, 4, 36) @ y.reshape(b, 4, 36).swapaxes(1, 2)
        assignment = costs[:, np.arange(4), PERMS].sum(-1).argmin(-1)
        y = y[np.arange(b)[:, None], PERMS[assignment]]
    return float(-(lp*y).sum()/targets.size), (np.exp(lp) - y)/targets.size


class Options:
    def __init__(self, seed):
        self.heads = TinyNet(0, 16, hidden=64, seed=seed, dim=12)

    def forward(self, x, targets=None, *, fixed=False):
        if x.ndim != 3 or x.shape[1:] != (9, 12) or not np.isfinite(x).all():
            raise ValueError("expected nine measured contexts")
        h, out = self.heads.forward(x)
        logits = out.reshape(len(x), 9, 4, 4).swapaxes(1, 2)
        if targets is None:
            return logits
        loss, grad = assign(logits, targets, fixed=fixed)
        return loss, _tower_grad(self.heads, x, h, grad.swapaxes(1, 2).reshape(out.shape))

    def step(self, x, targets, *, fixed=False):
        loss, grad = self.forward(x, targets, fixed=fixed)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grad.values()):
            raise ValueError("bad gradient")
        self.heads.adam_step(grad, lr=.008)
        return loss


class Completion(NamedTuple):
    answers: np.ndarray | None
    observations: tuple
    status: str


def resolve(candidates, read, *, budget, order=None):
    """Request evidence until all surviving completions agree, or abstain.

    Only unqueried answers are predictions. -1 marks a queried position.
    """
    if (candidates.ndim != 2 or not 1 <= len(candidates) <= 8 or candidates.shape[1] != 9
            or candidates.dtype.kind not in "iu"
            or np.any(candidates < 0) or np.any(candidates >= 4)
            or not isinstance(budget, int) or not 0 <= budget < 9):
        raise ValueError("invalid options")
    if order is not None and sorted(order) != list(range(9)):
        raise ValueError("invalid observation order")
    alive = candidates
    reads = []
    for step in range(budget+1):
        if (alive == alive[0]).all():
            output = alive[0].astype(int)
            output[reads] = -1
            return Completion(output, tuple(reads), "agreed")
        if step == budget:
            return Completion(None, tuple(reads), "ambiguous")
        if order is None:
            mass = np.eye(4)[alive].mean(0)
            gain = -(mass * np.log(np.maximum(mass, 1e-9))).sum(1)
            gain[reads] = -np.inf
            pos = int(gain.argmax())
        else:
            pos = int(order[step])
        reads.append(pos)
        heard = read(pos)
        if heard is None:
            return Completion(None, tuple(reads), "unusable")
        if not isinstance(heard, (int, np.integer)) or not 0 <= heard < 4:
            raise ValueError("bad response")
        alive = alive[alive[:, pos] == heard]
        if len(alive) == 0:
            return Completion(None, tuple(reads), "contradiction")
    raise AssertionError("unreachable")
