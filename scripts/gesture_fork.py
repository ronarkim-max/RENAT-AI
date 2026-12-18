"""Propose secondary motion from spatial latent history without changing the radial brief."""
import json
import sys
from pathlib import Path
import numpy as np
from scripts.gesture_gallery import radii,render,rmse
from scripts.gesture_latent import train,encode,sense,observe,transfer,N,FPS,KEY
from scripts.gesture_replay import adapt,measure


def branches(z,wanted):
    # Decompose slow latent history after removing constant and primary intent.
    histories = np.column_stack([z[np.maximum(0,np.arange(len(z))-d)] for d in (0,6,12,24)])
    smooth = np.pad(histories,((9,9),(0,0)),mode="edge")
    smooth = np.lib.stride_tricks.sliding_window_view(smooth,19,axis=0).mean(2)
    q = np.column_stack((np.ones(len(z)),wanted))
    residual = smooth-q@np.linalg.lstsq(q,smooth,rcond=None)[0]
    _,_,vt = np.linalg.svd(residual,full_matrices=False)
    axes = vt[:3].T.copy()
    for v in axes.T:
        if v[np.argmax(abs(v))]<0:
            v *= -1
    raw = residual@axes
    return raw/np.maximum(abs(raw).max(0),1e-8),axes


def propose(log):
    net = adapt()
    rows = []
    for k,code in enumerate(log["factored"][:3]):
        y,pred,_ = observe(net,k)
        z = net.forward(encode(sense(y,7200+k,(.04,.17,.28)[k])))[0]
        w = transfer(pred,code)
        modes,axes = branches(z,w)
        # Spatial phase is free. Prefer low acceleration at comparable scale.
        accel = np.mean(np.diff(modes,n=2,axis=0)**2,axis=0)
        which = int(accel.argmin())
        phase = 1.25*modes[:,which]
        wanted = .155+.141*w
        cmd = np.clip(w+5*(wanted-radii(k,w)),0,1)
        rows.append(dict(source=y.tolist(),control=cmd.tolist(),phase=phase.tolist(),
                         weights=axes.tolist(),choice=which,accel=accel.tolist(),
                         primary_overlap=float(np.corrcoef(w,phase)[0,1])))
    return rows


if __name__=="__main__":
    log = json.loads(Path(sys.argv[1]).read_bytes())
    rows = propose(log)
    dest = Path(sys.argv[2])
    render(rows,dest)
    obs = measure(dest)
    for k,row in enumerate(rows):
        target = transfer(np.array(row["source"]),KEY[k])
        row["rmse"] = rmse(obs[:,k],.155+.141*target)
        row["corr"] = float(np.corrcoef(target,obs[:,k])[0,1])
    print(json.dumps(rows,allow_nan=False))
