"""Learning a non-verbal basis for a previously unmeasured response.

The input at inference is only a set of 2D coordinates and measured columns.
The current work lives in the solution coefficients, never in persistent weights.
"""
import numpy as np

from .av_latent import _tower_grad
from .nn import TinyNet

ARCH = "genesis-response-basis/0.1"
RIDGE = .01


def _t(x):
    return x.swapaxes(-1,-2)


def validate(x, y, q):
    if (x.ndim != 2 or y.ndim != 2 or q.ndim != 2 or x.shape[1] != 2 or q.shape[1] != 2
            or not len(x) or len(y) != len(x) or not len(q) or not y.shape[1]
            or not all(np.isfinite(z).all() for z in (x,y,q))
            or np.min(x) < 0 or np.max(x) > 1 or np.min(q) < 0 or np.max(q) > 1):
        raise ValueError("expected finite observations and normalized coordinates")


def infer(f, y, p, *, ridge=RIDGE):
    """Ridge in the observation space, preserving the bias of the local work."""
    center = y.mean(-2,keepdims=True)
    gram = f @ _t(f)+ridge*np.eye(f.shape[-2])
    dual = np.linalg.solve(gram,y-center)
    cross = p @ _t(f)
    return center+cross@dual, gram, dual, cross


def expanded(x, learned):
    # Linear directions remain available in the learned and random controls.
    return np.concatenate([np.ones_like(x[..., :1]), x, learned], axis=-1)


class Response:
    def __init__(self, seed=0):
        self.basis = TinyNet(0,12,hidden=24,seed=seed,dim=2)

    def encode(self, u):
        x = 2*u-1
        _, z = self.basis.forward(x)
        return expanded(x,z)

    def predict(self, x, y, q):
        validate(x,y,q)
        return infer(self.encode(x),y,self.encode(q))[0]

    def loss_grad(self, u, target, n):
        """Backpropagate novel-query error through the example-wise solver.

        u and target contain a batch of *independent* simulated systems.
        Only the first n rows enter the fit. The remainder supervise the basis.
        """
        if (u.ndim != 3 or target.ndim != 3 or u.shape[:2] != target.shape[:2]
                or u.shape[-1] != 2 or not 1 <= n < u.shape[1]):
            raise ValueError("bad task batch")
        x = 2*u-1
        h,z = self.basis.forward(x)
        feats = expanded(x,z)
        f,p = feats[:, :n],feats[:, n:]
        pred, gram, dual, cross = infer(f,target[:, :n],p)
        error = pred-target[:, n:]
        loss = np.mean(error**2)
        g = 2*error/error.size
        dcross = g @ _t(dual)
        ddual = _t(cross) @ g
        dgram = -np.linalg.solve(_t(gram),ddual) @ _t(dual)
        df = _t(dcross) @ p + (dgram + _t(dgram)) @ f
        dp = dcross @ f
        dz = np.concatenate([df,dp],axis=1)[..., 3:]
        return loss,_tower_grad(self.basis,x,h,dz)


def polynomial(u, degree=2):
    a,b = (2*u-1).T
    cols = [np.ones_like(a),a,b,a*b]
    if degree == 2:
        cols.extend([a*a,b*b])
    return np.column_stack(cols)


def baseline(name, x, y, q):
    validate(x,y,q)
    if name == "nearest":
        distance = ((q[:, None]-x[None])**2).sum(-1)
        return y[distance.argmin(1)]
    if name == "bilinear":
        # Exact four-corner fit; additional evidence uses the same features.
        return polynomial(q,1) @ np.linalg.lstsq(polynomial(x,1),y,rcond=None)[0]
    if name == "quadratic":
        return infer(polynomial(x),y,polynomial(q))[0]
    if name == "rbf":
        def kernel(a,b):
            return np.exp(-((a[:,None]-b[None])**2).sum(-1)/(2*.46**2))
        mean = y.mean(0)
        return mean + kernel(q,x) @ np.linalg.solve(kernel(x,x)+RIDGE*np.eye(len(x)), y-mean)
    raise ValueError("unknown baseline")
