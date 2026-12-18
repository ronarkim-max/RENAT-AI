"""Exploratory experience compression. Read prior graphs without modifying them."""
import json
import sys
from time import perf_counter
import numpy as np
from scripts.grow_transfer import S,features,baseline,select,fields,targets,geometry


def compile_prior(x,y,graph):
    z = features(x,graph)
    # Preserve constant offsets separately. Weight each field equally.
    centered = (y-y.mean(0))/y.std(0)
    w = np.linalg.solve(z.T@z+.01*np.eye(z.shape[1]),z.T@centered)
    c = w@w.T/y.shape[1]
    c[3,3] += 1
    return c


def learned(z,c):
    return z@c@z[:S].T


def risk(k,y):
    pred,_ = select(k,y[:S])
    return np.sqrt(np.mean((pred-y[S:])**2,0))/np.maximum(y[S:].std(0),1e-9)


def run(log):
    banks = fields(8301)
    assert json.loads(json.dumps(banks[:2]))==log["banks"][:2]
    runs = []
    for row in log["runs"]:
        seed = row["seed"]
        graphs = {k:[(p,np.array(w)) for p,w in v] for k,v in row["graphs"].items()}
        x = np.random.default_rng(seed).uniform(-1,1,(256,3))
        y = np.column_stack([targets(b,x) for b in banks[:2]])
        start = perf_counter()
        c = compile_prior(x,y,graphs["chain"])
        elapsed = perf_counter()-start
        variants = {"chain":c, "diagonal":np.diag(c.diagonal()),
                    "flat":compile_prior(x,y,graphs["flat"]),
                    "random":compile_prior(x,y,graphs["random"])}
        rng = np.random.default_rng(8400+seed)
        item = dict(seed=seed,compile_seconds=elapsed,prior=c.tolist(),panels={})
        for i,name in enumerate(("smooth","rough","space")):
            v = rng.uniform(-1,1,(S+256,3))
            truth = geometry(v,8302) if i==2 else targets(banks[i+2],v)
            ref = baseline(v)
            z = features(v,graphs["chain"])
            methods = dict(math=ref,raw={"raw":z@z[:S].T/7})
            for k,m in variants.items():
                h = z if k in ("chain","diagonal") else features(v,graphs[k])
                methods[k] = {k:learned(h,m)}
            # Equal smooth backup for each representation, including a math-only control.
            for k in ("chain","flat","random","raw","poly2"):
                mat = ref[k] if k in ref else methods[k][k]
                methods[k+"_mix"] = {"mix":mat/np.mean(np.diag(mat[:S]))+ref["1.0"]*.15}
            item["panels"][name] = {key:risk(m,truth).tolist() for key,m in methods.items()}
        runs.append(item)
    return runs


if __name__=="__main__":
    with open(sys.argv[1]) as src:
        print(json.dumps(run(json.load(src)),allow_nan=False))
