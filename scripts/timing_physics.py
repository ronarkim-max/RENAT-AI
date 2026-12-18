"""Frozen transfer to reset nonlinear pendula. One unit velocity kick at each event."""
import json
import sys
from time import perf_counter
import numpy as np
from scripts.timing_probe import GRID,Q,forward,pool,gaussian


def pendulum(n,steps):
    rng = np.random.default_rng(2731)
    w = rng.uniform(.6,2.6,n)
    drag = rng.uniform(.04,.4,n)
    angle = np.zeros(n)
    speed = np.ones(n)
    out = []
    dt = 1/steps
    for k in range(1,9*steps+1):
        # Semi-implicit Euler between kicks.
        speed -= dt*(w*w*np.sin(angle)+drag*speed)
        angle += dt*speed
        if k>=steps and k%(steps//16)==0:
            # Work of second kick minus isolated work, unit inertia.
            out.append(.5*((speed+1)**2-speed**2)-.5)
    return np.stack(out,axis=1)


def run(runs):
    train = pool(2400,4096,"same")
    mu,cov = train.mean(0),np.cov(train.T)
    start = perf_counter()
    f = pendulum(512,512)
    elapsed = perf_counter()-start
    check = pendulum(512,256)
    out = dict(seconds=elapsed, convergence=float(np.max(np.abs(check-f))),rows=[])
    for m in runs:
        p = {k:np.array(v) for k,v in m["weights"].items()}
        trace = forward(p,f,m["kind"])
        t,y = [np.stack([v[k] for v in trace],axis=1) for k in (2,3)]
        linear = np.stack([np.interp(GRID[Q],a[i],b[i]) for a,b in zip(t,y)
                           for i in [np.argsort(a)]])
        errors = {k:np.sqrt(np.mean((v-f[:,Q])**2,axis=1)).tolist()
                  for k,v in dict(net=trace[-1][-1],linear=linear,gp=gaussian(mu,cov,t,y)).items()}
        out["rows"].append(dict(seed=m["seed"],kind=m["kind"],errors=errors))
    return out


if __name__=="__main__":
    with open(sys.argv[1]) as src:
        print(json.dumps(run(json.load(src)["runs"]),allow_nan=False))
