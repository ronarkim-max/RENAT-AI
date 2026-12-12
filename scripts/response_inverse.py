"""Suggest continuous alternatives from eight responses, without access to a work."""
import json
from pathlib import Path
import sys

import numpy as np

from genesis import response
from scripts import response_replay as replay

LIMIT = np.array([.5,.75])


def distance(y, target):
    if not np.isfinite(y).all() or not np.all(y[...,1] > 0):
        raise ValueError("invalid levels")
    return np.max(np.abs(np.stack([y[...,0]-target[0],
                                   20*np.log10(y[...,1]/target[1])],-1))/LIMIT,axis=-1)


def propose(obs, target, trained):
    x = np.array([r["uv"] for r in obs])
    y = np.array([r["measured"][:2] for r in obs])
    if not np.array_equal(x, replay.POOL[list(replay.FIRST+replay.FIXED[0])]):
        raise ValueError("unexpected budget")
    if target.shape != (2,) or not np.isfinite(target).all() or target[1] <= 0:
        raise ValueError("invalid target")
    # Midpoints of 80 equal intervals: no location was used for the eight fits.
    axis = (np.arange(80)+.5)/80
    q = np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    responses = {key:response.baseline(key,x,y,q) for key in ("quadratic","rbf")}
    if trained:
        estimates = np.stack([net.predict(x,y,q) for net in trained.values()])
        responses["ensemble"] = estimates.mean(0)
    else:
        responses["bilinear"] = response.baseline("bilinear",x,y,q)
        estimates = np.stack(list(responses.values()))
    results = {}
    for name,pred in responses.items():
        valid = (pred[:,1] > 0) & (pred[:,1] < 1)
        loss = np.full(len(pred),np.inf)
        loss[valid] = distance(pred[valid],target)
        i = int(np.argmin(loss))
        if not np.isfinite(loss[i]):
            raise ValueError("no physical proposal")
        results[name] = dict(uv=q[i].tolist(),predicted=pred[i].tolist(),predicted_cost=float(loss[i]),
                             spread=estimates[:,i].std(0).tolist())
    return results


if __name__ == "__main__":
    request=json.load(sys.stdin)
    if set(request) != {"observations","target"}:
        raise ValueError("expected measurements only")
    simple = len(sys.argv)>2 and sys.argv[2]=="simple"
    result = propose(request["observations"],np.asarray(request["target"]),
                     {} if simple else replay.models(Path(sys.argv[1])))
    print(json.dumps(result,allow_nan=False))
