"""Learn to match oriented events and compose heard timbres from one new work.

A path joins three distinct support events. One visual role matches the first
query panel, the other the last. A shared key network and two internal visual
matches determine which support sounds to feed to the learned composer.
The path topology is an inductive bias. No row IDs or algebra in inference.
"""
from itertools import permutations

import numpy as np

from .av_latent import _tower_grad
from .av_relation import log_probs
from .nn import TinyNet

ARCH = "genesis-av-composition/0.1"
SHARED_ARCH = "genesis-av-composition-shared/0.1"
S = 7
PATHS = np.array(list(permutations(range(S), 3)))
I, J, K = PATHS.T
FIRST, LAST = np.eye(S)[I], np.eye(S)[K]
ROW, COL = np.eye(S*S)[J*S+K], np.eye(S*S)[I*S+J]
SHARPNESS = 9.


def normalize(x):
    length = np.sqrt((x*x).sum(axis=-1, keepdims=True) + 1e-9)
    return x / length, length


def path_scores(keys):
    a, b = keys[:, :, 0], keys[:, :, 1]
    row = a @ a[:, :S].swapaxes(1, 2)
    col = b @ b[:, :S].swapaxes(1, 2)
    links = row[:, J, K] + col[:, I, J]
    return row[:, S:, I] + col[:, S:, K] + links[:, None]


def key_grad(keys, dscore):
    d = np.zeros_like(keys)
    internal = dscore.sum(1)
    for role, terminal, links in ((0, FIRST, ROW), (1, LAST, COL)):
        support, query = keys[:, :S, role], keys[:, S:, role]
        outer = dscore @ terminal
        bridge = (internal @ links).reshape(len(keys), S, S)
        d[:, S:, role] = outer @ support
        d[:, :S, role] = (outer.swapaxes(1, 2) @ query
                           + (bridge + bridge.swapaxes(1, 2)) @ support)
    return d


def backward(tower, h, d):
    return ((d @ tower.p["W2"]) * (1-h*h)) @ tower.p["W1"]


class Composer:
    def __init__(self, seed, shared=False):
        self.shared = shared
        self.key = (TinyNet(0, 1, hidden=8, seed=seed, dim=1) if shared
                    else TinyNet(0, 4, hidden=8, seed=seed, dim=3))
        self.mix = TinyNet(4, 0, hidden=48, seed=seed+1, dim=12)

    def forward(self, visual, heard, truth=None):
        if (visual.ndim != 4 or visual.shape[1:] != (16, 2, 4 if self.shared else 3)
                or heard.shape != (len(visual), S, 4) or not len(visual)
                or not np.isfinite(visual).all() or not np.isfinite(heard).all()
                or np.any(visual < 0) or np.any(heard.max(axis=-1) < .6)):
            raise ValueError("expected visible events and measured support audio")
        x = normalize(visual)[0]
        if self.shared:
            # Same scalar network for every orientation. Permuting all four
            # gradient channels preserves the dot products and the retrieval.
            x = (x[..., None] - .5)*2
        hv, z = self.key.forward(x)
        if self.shared:
            z = z[..., 0]
            z = z - z.mean(axis=-1, keepdims=True)
        keys, length = normalize(z)
        attention = np.exp(log_probs(SHARPNESS * path_scores(keys)))
        codes = np.eye(4)[heard.argmax(-1)]
        values = codes[:, PATHS].reshape(len(codes), len(PATHS), 12)
        context = attention @ values
        hc, logits = self.mix.forward(context)
        if truth is None:
            return logits, attention
        if (truth.shape != logits.shape[:2] or truth.dtype.kind not in "iu"
                or np.any(truth < 0) or np.any(truth >= 4)):
            raise ValueError("bad target packet classes")
        logp = log_probs(logits)
        wanted = np.eye(4)[truth]
        loss = -(logp*wanted).sum()/truth.size
        g = (np.exp(logp)-wanted)/truth.size
        grad_mix = _tower_grad(self.mix, context, hc, g)
        h = backward(self.mix, hc, g) @ values.swapaxes(1, 2)
        dscore = SHARPNESS * attention * (h - (h*attention).sum(-1, keepdims=True))
        dk = key_grad(keys, dscore)
        dz = (dk - keys*(dk*keys).sum(-1, keepdims=True))/length
        if self.shared:
            dz = (dz - dz.mean(axis=-1, keepdims=True))[..., None]
        grad_key = _tower_grad(self.key, x, hv, dz)
        return float(loss), grad_key, grad_mix

    def step(self, visual, heard, truth):
        loss, key, mix = self.forward(visual, heard, truth)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in [*key.values(), *mix.values()]):
            raise ValueError("invalid training update")
        self.key.adam_step(key, lr=.004)
        self.mix.adam_step(mix, lr=.008)
        return loss
