"""Compact causal response operator for experimental control channels.

A measured device code is reusable. Query inference only consumes the code
and present/past gesture samples. No trajectory simulator or identifier.
"""
import numpy as np

from .nn import TinyNet


def _tower(net, x):
    # Odd activations and zero biases guarantee a silent input stays silent.
    h = np.tanh(x @ net.p["W1"].T)
    return h, h @ net.p["W2"].T


def _grad(net, x, h, upstream):
    p = net.p
    dh = (upstream @ p["W2"])*(1-h*h)
    return dict(W2=upstream.T @ h, W1=dh.T @ x,
                b1=np.zeros_like(p["b1"]), b2=np.zeros_like(p["b2"]))


class ResponseOperator:
    """Two jointly trained maps with shared weights over time and lag."""

    def __init__(self, seed=3, width=12, rank=4):
        self.sender = TinyNet(0, rank, width, seed, dim=2)
        self.receiver = TinyNet(0, rank, width, seed+100, dim=1)
        self.rank = rank
        self.width = width

    def encode(self, measured):
        r = np.asarray(measured, dtype=float)
        if r.ndim != 3 or r.shape[-1] != 2 or not r.shape[1] or not np.isfinite(r).all():
            raise ValueError("expected [device, lag, two calibration impulses]")
        return _tower(self.sender, r)[1]

    def respond(self, code, gesture):
        z, x = np.asarray(code, dtype=float), np.asarray(gesture, dtype=float)
        if (z.ndim != 3 or x.ndim != 2 or z.shape[0] != x.shape[0] or z.shape[-1] != self.rank
                or not z.shape[1] or not x.shape[1] or not np.isfinite(z).all() or not np.isfinite(x).all()):
            raise ValueError("incompatible code or gesture")
        # Evaluate each new gesture sample once, then reuse its features at all lags.
        v = _tower(self.receiver, x[..., None])[1]
        y = np.zeros_like(x)
        for i in range(min(x.shape[1], z.shape[1])):
            y[:, i:] += np.einsum("btr,br->bt", v[:, :x.shape[1]-i], z[:, i])
        return y

    def loss_grad(self, r, history, targets):
        b, length = history.shape
        if r.shape != (b, length, 2) or targets.shape != (b,):
            raise ValueError("expected paired windows and scalar targets")
        a, x = r.reshape(-1, 2), history.reshape(-1, 1)
        ha, z = _tower(self.sender, a)
        hx, v = _tower(self.receiver, x)
        err = (z*v).reshape(b, -1).sum(1) - targets
        delta = np.repeat(2*err/b, length)[:, None]
        return float(np.mean(err**2)), _grad(self.sender, a, ha, delta*v), _grad(self.receiver, x, hx, delta*z)

    def pack(self):
        """Symmetric weight-only int8, one scale per matrix. No optimizer state."""
        matrices = []
        for net in (self.sender, self.receiver):
            for k in ("W1", "W2"):
                w = net.p[k]
                scale = float(np.max(np.abs(w)))/127 or 1.
                matrices.append([scale, np.rint(w/scale).astype(np.int8).ravel().tolist()])
        return dict(schema="response-op/1", width=self.width, rank=self.rank, matrices=matrices)

    @classmethod
    def unpack(cls, record):
        """Restore inference in float64. The packed representation is for storage."""
        dims = [record["width"], record["rank"]]
        if (record["schema"] != "response-op/1" or len(record["matrices"]) != 4
                or not all(type(x) is int and 1 <= x <= 256 for x in dims)):
            raise ValueError("invalid operator layout")
        model = cls(width=dims[0], rank=dims[1])
        for i, (scale, values) in enumerate(record["matrices"]):
            p = (model.sender, model.receiver)[i//2].p["W1" if i%2 == 0 else "W2"]
            if (type(scale) not in (int, float) or not 0 < scale <= 1e6 or len(values) != p.size
                    or not all(type(v) is int and -127 <= v <= 127 for v in values)):
                raise ValueError("invalid operator weights")
            p[:] = np.array(values).reshape(p.shape)*scale
        return model
