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


def retrieve_codes(visual, heard):
    """Three acoustic symbols per question from the measured support only."""
    if (visual.ndim != 4 or visual.shape[1:] != (16, 2, 4)
            or heard.shape != (len(visual), 7, 4) or not len(visual)
            or not np.isfinite(visual).all() or not np.isfinite(heard).all()
            or np.any(visual < 0) or np.any(heard.max(axis=-1) < .6)):
        raise ValueError("bad observed signals")
    indices = PATHS[path_scores(normalize(visual)[0]).argmax(-1)]
    codes = heard.argmax(-1)[np.arange(len(visual))[:, None, None], indices]
    return codes


def retrieve(visual, heard):
    codes = retrieve_codes(visual, heard)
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


def compile_choices(model: Options) -> bytes:
    """Snapshot four top-1 choices per discrete (left, centre, right) input.

    This is only the four-head, pointwise inference path. Keep the parent for
    logits, training or continuous inputs. Recompile after changing weights.
    """
    triples = np.indices((4, 4, 4)).reshape(3, 64).T
    x = np.eye(4)[triples].reshape(64, 1, 12)
    scores = model.forward(np.repeat(x, 9, axis=1))
    if not np.isfinite(scores).all():
        raise ValueError("non-finite predictions")
    ordered = np.sort(scores, axis=-1)
    if np.any(ordered[..., -1] - ordered[..., -2] <= 1e-10):
        raise ValueError("uncertain top-1 ordering")
    choice = scores.argmax(-1)
    if not (choice == choice[..., :1]).all():
        raise ValueError("position-dependent prediction")
    return (choice[..., 0] @ np.array([1, 4, 16, 64])).astype(np.uint8).tobytes()


def predict_codes(book: bytes, codes: np.ndarray) -> np.ndarray:
    """Look up measured integer triples from retrieve_codes, never round to a class."""
    if (not isinstance(book, bytes) or len(book) != 64 or codes.ndim != 3 or not len(codes)
            or codes.shape[1:] != (9, 3) or codes.dtype.kind not in "iu"
            or np.any(codes < 0) or np.any(codes >= 4)):
        raise ValueError("invalid table or measured codes")
    keys = codes[..., 0] * 16 + codes[..., 1] * 4 + codes[..., 2]
    packed = np.frombuffer(book, dtype=np.uint8)[keys]
    return (packed[:, None, :] >> np.array([0, 2, 4, 6], dtype=np.uint8)[None, :, None]) & 3


class TimbreNames(NamedTuple):
    """Per-work bijection. Use only where the *set* of rules is label-exchangeable."""
    renamed: np.ndarray
    original: np.ndarray

    def encode(self, labels):
        return self._map(labels, self.renamed)

    def decode(self, labels):
        return self._map(labels, self.original)

    @staticmethod
    def _map(labels, table):
        if (labels.ndim != 3 or len(labels) != len(table) or labels.dtype.kind not in "iu"
                or np.any(labels < 0) or np.any(labels >= 4)):
            raise ValueError("expected batched timbre codes")
        return table[np.arange(len(table))[:, None, None], labels]


def timbre_names(codes: np.ndarray) -> TimbreNames:
    """Name timbres by first occurrence in measured context, centre first.

    No target or query audio is used. Unheard codes keep relative index order.
    An optional training and inference transform, not a compatible change to the
    interpretation of an existing weight file. Never use it for ordered values.
    """
    if (codes.ndim != 3 or not len(codes) or codes.shape[1:] != (9, 3)
            or codes.dtype.kind not in "iu" or np.any(codes < 0) or np.any(codes >= 4)):
        raise ValueError("invalid measured codes")
    if not (codes[:, :, 1] == codes[:, :1, 1]).all():
        raise ValueError("expected one shared centre per work")
    ordered = codes[:, :, [1, 0, 2]].reshape(len(codes), -1)
    all_codes = np.broadcast_to(np.arange(4), (len(codes), 4))
    present = np.concatenate((ordered, all_codes), axis=1)
    first = (present[..., None] == np.arange(4)).argmax(1)
    original = first.argsort(1)
    return TimbreNames(original.argsort(1), original)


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
