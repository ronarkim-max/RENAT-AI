"""Blind state-field transfer. Simulation resets only. No physical probing."""
import json
from pathlib import Path
from time import perf_counter
import scipy
from scipy.interpolate import RBFInterpolator
from scripts.grow_guard import metadata
from scripts.grow_rollout import np,random,random_law,rollout,step,predictor,targets,S,DT

ROOT = Path(__file__).resolve().parents[1]/"research/genesis/operator-2026-12-17"


def corpus(seed,n):
    rng = random.Random(seed)
    laws = []
    while len(laws)<n:
        law = random_law(rng)
        if law["n"]==2:
            laws.append(law)
    return laws


def assets():
    row = json.loads((ROOT/"growth.json").read_bytes())["runs"][0]
    exp = json.loads((ROOT/"reuse.json").read_bytes())[0]
    assert row["seed"]==exp["seed"]==3
    return [(p,np.asarray(w)) for p,w in row["graphs"]["chain"]],np.asarray(exp["prior"])


def measure(laws,x):
    return np.column_stack([targets(law["f"],x)*law["scale"] for law in laws])


def probes():
    return np.array([[r,0,0] if j==0 else [0,r,0] for j in range(2) for r in (-6,-2,2,6)])


def estimates(x,y,far):
    slopes = np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0]
    local = -np.column_stack((slopes[0,::2],slopes[1,1::2]))
    # Cancel constant forcing, compare inner and outer secants on both sides.
    paired = np.column_stack([(far[4*k+1,k::2]-far[4*k,k::2]+
                               far[4*k+3,k::2]-far[4*k+2,k::2])/(-8) for k in range(2)])
    return {"local":local,"paired":paired}


def fit(name,x,y,graph,prior):
    if name=="scipy":
        model = RBFInterpolator(x,y,smoothing=.001,kernel="thin_plate_spline",degree=1)
        def apply(v):
            return model(v).reshape(len(v),-1,2)[np.arange(len(v)),np.arange(len(v))]
        return apply
    return predictor(name,graph,prior,x,y)


def extend(model,c):
    rate = np.clip(c,.05,1/DT)
    def apply(v):
        b = np.clip(v,-1,1)
        return model(b)-rate*(v[:,:2]-b[:,:2])
    return apply


def evaluate(laws,seed,steps=600):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1,1,(S,3))
    u = np.repeat(rng.uniform(-1,1,steps//10),10)
    start = perf_counter()
    graph,prior = assets()
    loaded = perf_counter()-start
    start = perf_counter()
    y = measure(laws,x)
    local_time = perf_counter()-start
    start = perf_counter()
    far = measure(laws,probes())
    extra = perf_counter()-start
    est = estimates(x,y,far)
    start = perf_counter()
    truth,bad = rollout(lambda v:step(laws,v),u,len(laws))
    assert not bad.any()
    ref = perf_counter()-start
    escape = (abs(truth)>1).any(axis=(0,2))
    result = dict(scipy=scipy.__version__,load=loaded,local=local_time,extra=extra,
                  reference=ref,local_energy=float((x*x).sum()),extra_energy=float((probes()**2).sum()),
                  escape=escape.tolist(),trials={})
    for name in ("poly","mix","scipy"):
        start = perf_counter()
        f = fit(name,x,y,graph,prior)
        cost = perf_counter()-start
        for key,rate in {"raw":None,**est}.items():
            model = f if rate is None else extend(f,rate)
            start = perf_counter()
            pred,dead = rollout(model,u,len(laws))
            elapsed = perf_counter()-start
            err = np.sqrt(np.mean((truth-pred)**2,axis=(0,2)))
            err[dead] = 1e6
            result["trials"][name+"_"+key] = dict(fit=cost,seconds=elapsed,
                 dead=int(dead.sum()),errors=err.tolist(),median=float(np.median(err)),
                 p90=float(np.quantile(err,.9)))
    # Audit only, after all blind predictions.
    _,c = metadata(laws)
    result["estimates"] = {k:dict(nonpositive=int((v<=0).sum()),mae=float(abs(v-c).mean()),
                                    values=v.tolist()) for k,v in est.items()}
    return result


if __name__=="__main__":
    print(json.dumps(evaluate(corpus(10101,64),10102),allow_nan=False))
