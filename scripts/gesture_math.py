"""Robust non-neural circle fit control for the independent disturbance panel."""
import json
from time import perf_counter
from scripts.gesture_latent import np,sense,encode,train
from scripts.gesture_replay import adapt


def robust(x):
    center = x.mean(1)
    for _ in range(4):
        r = np.linalg.norm(x-center[:,None,:],axis=2)
        err = abs(r-np.median(r,axis=1,keepdims=True))
        keep = err<=np.quantile(err,.60,axis=1,keepdims=True)
        a = np.concatenate((2*x,np.ones_like(x[:,:,:1])),axis=2)*keep[:,:,None]
        y = (x*x).sum(2,keepdims=True)
        center = np.linalg.solve(a.transpose(0,2,1)@a+1e-9*np.eye(3),
                                 a.transpose(0,2,1)@y)[:,:2,0]
    return (np.median(np.linalg.norm(x-center[:,None,:],axis=2),axis=1)-.22)/.6


def run():
    base,head = train(),adapt()
    out = {}
    for i,k in enumerate((0,.04,.12,.17,.28,.35,.45)):
        y = np.random.default_rng(9001+i).uniform(0,1,1024)
        x = sense(y,9100+i,k)
        results = {}
        for name,fn in (("median",lambda p:(np.median(np.linalg.norm(p-p.mean(1,keepdims=True),axis=2),axis=1)-.22)/.6),
                        ("robust",robust),("old",lambda p:base.forward(encode(p))[1][:,1]),
                        ("adapt",lambda p:head.forward(encode(p))[1][:,1])):
            times = []
            for _ in range(5):
                start = perf_counter()
                v = fn(x).clip(0,1)
                times.append(perf_counter()-start)
            results[name] = dict(rmse=float(np.mean((v-y)**2)**.5),seconds=float(np.median(times)))
        out[str(k)] = results
    return out


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
