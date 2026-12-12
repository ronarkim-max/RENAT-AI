"""One bounded local correction using measured residuals only."""
import json
import sys

import numpy as np

from scripts.response_inverse import LIMIT


def propose(observations,target):
    # A crossed grid can repeat a point when different hypotheses agree.
    by_coord = {}
    for obs in observations:
        uv = tuple(obs["uv"])
        val = tuple(obs["measured"][:2])
        if uv in by_coord and by_coord[uv] != val:
            raise ValueError("unstable duplicate render")
        by_coord[uv] = val
    x = np.asarray(list(by_coord),dtype=float)
    y = np.asarray(list(by_coord.values()),dtype=float)
    if (x.ndim!=2 or x.shape[1]!=2 or len(x)<4 or y.shape!=x.shape or
            not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(target).all())
            or x.min()<0 or x.max()>1 or y[:,1].min()<=0 or target[1]<=0):
        raise ValueError("invalid corrective evidence")
    residual = np.column_stack([y[:,0]-target[0],20*np.log10(y[:,1]/target[1])])/LIMIT
    cost = np.max(abs(residual),axis=1)
    k = int(cost.argmin())
    if cost[k]<=1:
        raise ValueError("already sufficient")
    dx = x-x[k]
    weight = (1+(dx*dx).sum(1)/.24**2)**-1
    # Fit local slopes about the actual best point. Damped inverse, then
    # box-constrained projection including all edge optima, not just clipping.
    slope = np.linalg.lstsq(np.vstack([dx*weight[:,None],.02*np.eye(2)]),
                            np.vstack([(residual-residual[k])*weight[:,None],np.zeros((2,2))]),
                            rcond=None)[0]
    system = slope@slope.T+.05*np.eye(2)
    rhs = -slope@residual[k]
    lo,hi = np.maximum(-.12,-x[k]),np.minimum(.12,1-x[k])
    directions = [np.clip(np.linalg.solve(system,rhs),lo,hi)]
    for j in (0,1):
        h = 1-j
        for bound in (lo[j],hi[j]):
            d = np.zeros(2)
            d[j] = bound
            d[h] = np.clip((rhs[h]-system[h,j]*bound)/system[h,h],lo[h],hi[h])
            directions.append(d)
    delta = min(directions,key=lambda u: u@system@u-2*u@rhs)
    first = np.clip(x[k]+.55*delta,0.,1.)
    last = np.clip(x[k]+delta,0.,1.)
    # If an axis is effectively immobile, include a small interior probe.
    for i in range(2):
        if abs(first[i]-last[i])<.003:
            first[i] = np.clip(x[k,i]+(.015 if x[k,i]<.5 else -.015),0.,1.)
    return dict(anchor=x[k].tolist(),slope=slope.tolist(),direction=delta.tolist(),
                grid=np.stack([first,last],axis=1).tolist(), n=len(x))


if __name__ == "__main__":
    r = json.load(sys.stdin)
    print(json.dumps(propose(r["observations"],np.asarray(r["target"])),allow_nan=False))
