"""Frozen crosscheck using actual Genesis random_law vector fields, state trajectories only."""
import json
import random
import sys
from time import perf_counter
import numpy as np
from genesis.invent import random_law,DT
from scripts.grow_transfer import targets,features,S,R


def suite():
    rng = random.Random(8800)
    laws = []
    while len(laws)<48:
        law = random_law(rng)
        if law["n"]==2:
            laws.append(law)
    return laws


def step(laws,x):
    return np.array([targets(law["f"],v[None])[0]*law["scale"] for law,v in zip(laws,x)])


def predictor(name,graph,c,support,y):
    z = features(support,graph)
    def gram(x):
        d = x@support.T
        if name=="linear":
            return 1+d
        if name=="poly":
            k = (1+d)**2
        elif name=="raw":
            k = features(x,graph)@z.T
        else:
            k = features(x,graph)@c@z.T
        if name in ("raw","prior"):
            return k/7 if name=="raw" else k
        rbf = np.exp(-np.sum((x[:,None,:]-support[None,:,:])**2,axis=2))
        return k/scale+.15*(1+rbf)
    if name=="poly":
        scale = np.mean((1+np.sum(support**2,1))**2)
    else:
        scale = np.trace(z@c@z.T)/S
    k = gram(support)
    scores,heads = [],[]
    for reg in R:
        inv = np.linalg.inv(k+reg*np.eye(S))
        a = inv@y
        scores.append(np.mean((a/np.diag(inv)[:,None])**2,axis=0))
        heads.append(a)
    head = np.stack(heads)[np.argmin(scores,axis=0),:,np.arange(y.shape[1])].reshape(-1,2,S)
    return lambda x: np.einsum("bs,bds->bd",gram(x),head)


def rollout(f,u,n):
    state = np.tile([.1,.11],(n,1))
    trace = []
    dead = np.zeros(n,bool)
    for a in u:
        state = state+DT*f(np.column_stack((state,np.full(n,a))))
        dead |= (~np.isfinite(state)).any(1)|(np.abs(state)>1e6).any(1)
        state[dead] = 0
        trace.append(state)
    return np.array(trace),dead


def run(graphs,priors):
    laws = suite()
    u = np.repeat(np.random.default_rng(8801).uniform(-1,1,20),10)
    truth,dead = rollout(lambda x:step(laws,x),u,len(laws))
    assert not dead.any()
    result = dict(laws=laws,ood=(np.max(abs(truth),axis=(0,2))>1).tolist(),runs=[])
    for row,exp in zip(graphs["runs"],priors):
        assert row["seed"]==exp["seed"]
        graph = [(p,np.array(w)) for p,w in row["graphs"]["chain"]]
        support = np.random.default_rng(8802+row["seed"]).uniform(-1,1,(S,3))
        y = np.column_stack([targets(law["f"],support)*law["scale"] for law in laws])
        out = {}
        for name in ("linear","raw","prior","mix","poly"):
            start = perf_counter()
            f = predictor(name,graph,np.array(exp["prior"]),support,y)
            fit = perf_counter()-start
            start = perf_counter()
            pred,dead = rollout(f,u,len(laws))
            seconds = perf_counter()-start
            rmse = np.sqrt(np.mean((truth-pred)**2,axis=(0,2)))
            rmse[dead] = 1e6
            out[name] = dict(errors=rmse.tolist(),median=float(np.median(rmse)),
                             p90=float(np.quantile(rmse,.9)),failures=int(dead.sum()),
                             fit=fit,seconds=seconds)
        result["runs"].append(out)
    return result


if __name__=="__main__":
    with open(sys.argv[1]) as g,open(sys.argv[2]) as p:
        print(json.dumps(run(json.load(g),json.load(p)),allow_nan=False))
