"""Train frequency-dependent weighting of two visual separation cues.

A shared visual query reads the whole mono envelope and each frequency's
envelope. A second shared MLP reads both panels' matches, including the time
coherence of a bin with the whole mixture. Symmetric gains preserve order.
"""
import numpy as np

from . import av_separate as base
from .av_latent import _tower_grad
from .nn import TinyNet

ARCH = "genesis-av-band-fusion/0.1"


def envelopes(spec, bins=None):
    # Compute the broadband summary from the whole mixture in both paths.
    broadband = base.unit((np.sum(np.abs(spec)**2, -1, keepdims=True))**.25, -2)[0]
    a = base.sound(spec if bins is None else spec[:, bins])
    return np.concatenate([a, broadband], axis=-1)


def _queries(c, global_match, coherence):
    return np.stack(np.broadcast_arrays(
        c, c[:, ::-1], global_match, global_match[:, ::-1], coherence), axis=-1)


class Fusion(base.Separator):
    def __init__(self, seed=0):
        super().__init__(seed)
        self.gate = TinyNet(0, 2, hidden=12, seed=seed+121, dim=5)

    def forward(self, x, sound, target=None, *, fixed=False, gains=False):
        """Last audio channel summarizes the full mixture, never a target."""
        h, z = self.visual.forward(x)
        u, norm = base.unit(z[..., 0], -1)
        match = u @ sound
        c, glob = match[..., :-1], match[..., -1:]
        coherence = sound[:, :, -1:].swapaxes(1, 2) @ sound[:, :, :-1]
        q = _queries(c, glob, coherence)
        hg, zg = self.gate.forward(q)
        s = base.sigmoid(zg)
        g = s.sum(axis=1)
        if fixed:
            if target is not None:
                raise ValueError("fixed fusion is an inference ablation")
            g = np.ones_like(g)
        if gains:
            return g
        dc = base.SCALE*(c[:, 0]-c[:, 1])
        db = z[:, 0, :, 1]-z[:, 1, :, 1]
        logits = (g[..., 0]*dc)[:, None, :] + db[:, :, None]*g[:, None, :, 1]
        mask = base.sigmoid(logits)
        if target is None:
            return mask
        loss = (target[:, 0]*np.logaddexp(0, -logits)
                + target[:, 1]*np.logaddexp(0, logits)).sum()/len(x)
        d = (mask*target.sum(1)-target[:, 0])/len(x)
        dz = np.empty_like(z)
        dz[:, 0, :, 1] = (d*g[:, None, :, 1]).sum(-1)
        dz[:, 1, :, 1] = -dz[:, 0, :, 1]
        col = d.sum(1)
        dg = np.stack([col*dc, (d*db[:, :, None]).sum(1)], axis=-1)
        dlogits = dg[:, None]*s*(1-s)
        gate_grad = _tower_grad(self.gate, q, hg, dlogits)
        dq = ((dlogits @ self.gate.p["W2"])*(1-hg**2)) @ self.gate.p["W1"]
        m = base.SCALE*col*g[..., 0]
        dm = np.empty_like(match)
        dm[..., :-1] = np.stack([m, -m], axis=1) + dq[..., 0] + dq[:, ::-1, :, 1]
        dm[..., -1] = (dq[..., 2] + dq[:, ::-1, :, 3]).sum(-1)
        du = dm @ sound.swapaxes(1, 2)
        dz0 = (du-u*(u*du).sum(-1, keepdims=True))/norm
        dz[..., 0] = dz0-dz0.mean(-1, keepdims=True)
        return loss, _tower_grad(self.visual, x, h, dz), gate_grad

    def separate(self, panels, mixture, *, sr=22050, fps=24, fixed=False):
        spec = base.stft(mixture)
        x = base.visual(panels, len(mixture), sr=sr, fps=fps)
        mask = self.forward(x[None], envelopes(spec)[None], fixed=fixed)[0]
        return base.reconstruct(mixture, spec, mask)
