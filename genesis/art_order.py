"""Cross-resolution order check for the 64 requested instants of a score.

Layout alone is not a cryptographic timestamp. The caller separately checks
the request, stream digests, view, revision, and independent samples.
"""
from __future__ import annotations

import numpy as np

from .art_perception import InsufficientEvidence


def thumbnail(frames):
    n,h,w,_ = frames.shape
    if (h,w) not in ((100,160),(240,384)) or frames.dtype != np.uint8:
        raise InsufficientEvidence("unsupported witness")
    # The two viewport grids share exact 5x5 / 12x12 pixel cell boundaries.
    grid = frames[...,:3].reshape(n,20,h//20,32,w//32,3)
    return grid.mean(axis=(2,4),dtype=np.float64).reshape(n,-1)/255


def costs(coarse, detail):
    if coarse.shape!=(64,100,160,4) or detail.shape!=(64,240,384,4):
        raise InsufficientEvidence("expected one coarse and one fine frame per instant")
    x,y = thumbnail(coarse),thumbnail(detail)
    x2, y2 = (x*x).sum(1), (y*y).sum(1)
    denom = x2[:,None]+y2[None,:]
    if min(x2.min(),y2.min()) <= 0:
        raise InsufficientEvidence("black witness")
    # Symmetric, relative error. Empty black surroundings cannot drown out a mismatch.
    return np.maximum(0., denom - 2*x@y.T)/denom


def assess(c):
    if (c.shape != (64,64) or not np.isfinite(c).all() or np.min(c)<0):
        raise InsufficientEvidence("malformed cost matrix")
    diagonal = c.diagonal()
    # Alternate assignments decompose into cycles. Reject even one cheaper cycle,
    # without imposing a total ordering on very similar adjacent frames.
    delta = c-diagonal[:,None]
    np.fill_diagonal(delta,np.inf)
    for k in range(len(delta)):
        delta = np.minimum(delta,delta[:,k,None]+delta[k,None,:])
        if delta.diagonal().min() <= 1e-12:
            break
    ambiguous = bool(delta.diagonal().min() <= 1e-12)
    peak = float(diagonal.max())
    return dict(consistent=not ambiguous and peak < .05, ambiguous=ambiguous,
                worst_relative_squared=peak,
                nearest_conflicts=int(np.sum(c.min(1) + 1e-12 < diagonal)))


def verify(coarse, detail):
    result=assess(costs(coarse, detail))
    if not result["consistent"]:
        raise InsufficientEvidence("fine frame order or appearance is not supported")
    return result
