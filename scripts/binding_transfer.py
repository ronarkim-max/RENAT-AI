"""Synthetic regression of delayed influence, transfer to Table receipts.
No audio fitting. All signals reduced to summary statistics before evaluation.
"""
import sys
import json
from pathlib import Path
from time import perf_counter
from scripts.binding_cross import np,space,sound,read_pixels,coefficients,summarize,corr
from genesis.nn import TinyNet


def artificial(seed,n):
    rng = np.random.default_rng(seed)
    r = rng.uniform(-.9,.9,n)
    a = rng.uniform(.7,1.3,n)
    b = rng.uniform(-.5,.5,n)
    return np.column_stack((r,a+r*b,b+r*a)),b[:,None]


def train(seed):
    x,y = artificial(19001,8192)
    rng = np.random.default_rng(seed)
    model = TinyNet(1,1,16,seed,dim=3)
    for k in range(1600):
        i = rng.integers(len(x),size=96)
        _,_,g = model.loss_grad(x[i],np.zeros(len(i),int),y[i])
        model.adam_step(g,.01 if k<1250 else .002)
    return model


def moments(ref,x):
    def dot(a,b):
        return np.einsum("ij,ij->i",a,b)
    a = ref.reshape(-1,4000).astype(float)
    z,d = a[:-6],a[6:]
    y = x.reshape(-1,4000)[6:].astype(float)
    g = np.sum(y*d)/np.sum(d*d)
    if g<=0:
        raise ValueError("reference mismatch")
    y /= g
    nz = np.sqrt(dot(z,z)).clip(1e-9)
    nd = np.sqrt(dot(d,d)).clip(1e-9)
    return np.column_stack((dot(z,d)/(nz*nd),dot(y,d)/(nd*nd),dot(y,z)/(nd*nz))),nd/nz


def measure(root,i):
    def folder(k):
        return root/"space01"/(str(i)+"-"+k)
    vis = np.stack([space(read_pixels(folder(k))[0]) for k in ("projected","changed")])
    ref = sound(folder("changed"))
    data = []
    for k in ("fixed","reobserved","shuffled"):
        x = sound(folder(k))
        a,keep = coefficients(x,ref)
        m,t = moments(ref,x)
        mg,tg = moments(ref,.5*x)
        np.testing.assert_allclose(m,mg,atol=1e-10)
        np.testing.assert_allclose(t,tg)
        data.append((a,m,t))
    return vis,keep,data


def run_case(observation,mode):
    vis,keep,data = observation
    start = perf_counter()
    traces = []
    for a,m,t in data:
        if mode=="exact":
            # Independently recompute the mathematically matched projection.
            r,p,q = m.T
            val = (q-r*p)/np.maximum(1-r*r,1e-12)*t
            if not np.isfinite(val).all():
                raise ValueError("non-finite")
        elif mode=="simple":
            val = m[:,2]*t
        else:
            val = mode.forward(m)[1][:,1]*t
        traces.append(val[1:][keep[1:]])
    elapsed = perf_counter()-start
    def score(v):
        return np.array([[corr(w[:-7][keep[1:]],z) for z in traces] for w in v])
    m = score(vis)
    d = summarize(m[:,:2])
    d.update(seconds=elapsed,ordered=bool(m[0,0]>m[0,2]),order_gap=float(m[0,0]-m[0,2]))
    if mode=="exact":
        null = []
        for shift in range(1,vis.shape[1]):
            s = score(np.roll(vis,shift,axis=1))
            null.append(s[0,0]+s[1,1]-s[0,1]-s[1,0])
        d.update(shift_count=len(null),at_least_observed=int(np.sum(np.array(null)>=d["margin"])))
    return d


def run(root):
    cases = [measure(root,i) for i in (0,3)]
    out = {}
    for name in ("exact","simple",3,17,41):
        start = perf_counter()
        mode = train(name) if isinstance(name,int) else name
        record = dict(train_seconds=perf_counter()-start)
        if isinstance(name,int):
            x,y = artificial(19002,2048)
            record.update(weights={k:v.tolist() for k,v in mode.p.items()},
                          heldout_rmse=float(np.mean((mode.forward(x)[1][:,1:]-y)**2)**.5))
        record["panels"] = [run_case(case,mode) for case in cases]
        out[str(name)] = record
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False))
