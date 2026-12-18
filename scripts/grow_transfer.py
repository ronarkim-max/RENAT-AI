"""Constructive neural transfer using Genesis ev, no program search or locked inputs."""
import json
import random
from time import perf_counter
import numpy as np
from genesis.invent import ev

S = 24
R = (1e-5,.001,.03,.3)


def values(expr,x):
    return np.broadcast_to(ev(expr,x[:,:2].T,x[:,2]),(len(x),))


def fields(test_seed=None):
    rng = random.Random(8100)
    x = np.random.default_rng(8101).uniform(-1,1,(129,3))
    basis = np.column_stack((x,np.ones(len(x))))
    seen = []
    def make(depth,rough):
        if not depth or rng.random()<.17:
            return rng.choice([("var",0),("var",1),("u",),("c",round(rng.uniform(-2,2),3))])
        op = rng.choice(["sin","sq","tanh","add","mul","sub"]+(["max","abs","min"] if rough else []))
        args = [make(depth-1,rough) for _ in range(1 if op in ("abs","sin","tanh","sq") else 2)]
        return (op,*args)
    banks = []
    for rough in (False,True,False,True):
        if len(banks)==2 and test_seed is not None:
            rng = random.Random(test_seed)
        bank = []
        for _ in range(5000):
            e = ("tanh",make(4,rough))
            if rough and not any(op in str(e) for op in ("abs","min","max")):
                continue
            y = values(e,x)
            residual = y-basis@np.linalg.lstsq(basis,y,rcond=None)[0]
            if residual.std()<.04:
                continue
            unit = (y-y.mean())/np.linalg.norm(y-y.mean())
            if seen and np.max(np.abs(np.array(seen)@unit))>.995:
                continue
            bank.append(e)
            seen.append(unit)
            if len(bank)==32:
                break
        assert len(bank)==32
        banks.append(bank)
    return banks


def targets(bank,x):
    return np.column_stack([values(e,x) for e in bank])


def geometry(x,seed=8102):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-.6,.6,(32,3))
    return np.linalg.norm(x[:,None,:]-centers,axis=2)


def features(x,nodes):
    cols = [x[:,i] for i in range(3)]+[np.ones(len(x))]
    for parent,w in nodes:
        v = x@w[:3]+w[3]
        if parent>=0:
            v += w[4]*cols[4+parent]
        cols.append(np.tanh(v))
    return np.column_stack(cols)


def grow(x,y,nodes,rng,chain):
    y = (y-y.mean(0))/y.std(0)
    for _ in range(12):
        z = features(x,nodes)
        q = np.linalg.qr(z,mode="reduced")[0]
        resid = y-q@(q.T@y)
        # Candidate parents include the raw coordinates and at most one frozen unit.
        parents = rng.integers(-1,max(1,len(nodes)),128)
        if not chain or not nodes:
            parents[:] = -1
        w = rng.normal(size=(5,128))*1.6
        w[4,parents<0] = 0
        v = np.tanh(z[:,:4]@w[:4]+z[:,4+parents]*w[4])
        u = v-q@(q.T@v)
        gain = ((u.T@resid)**2).sum(1)/((u*u).sum(0)+.01)
        i = gain.argmax()
        parent = int(parents[i])
        design = z[:,:4] if parent<0 else z[:,[0,1,2,3,4+parent]]
        weight = w[:design.shape[1],i].copy()
        # Variable projection: refine weights while analytically eliminating readout.
        for step in range(16):
            v = np.tanh(design@weight)
            u = v-q@(q.T@v)
            c = resid.T@u
            d = u@u+.01
            grad = design.T@((1-v*v)*(resid@c-u*(c@c)/d))
            proposal = weight+.15*grad/(np.linalg.norm(grad)+1e-12)
            new = np.tanh(design@proposal)
            new -= q@(q.T@new)
            if np.sum((new@resid)**2)/(new@new+.01) <= c@c/d:
                break
            weight = proposal
        nodes.append((parent,weight))
    return nodes


def kernels(x,nodes):
    z = features(x,nodes)
    return z@z[:S].T/(z.shape[1]/4)


def baseline(x):
    k = x@x[:S].T
    dist = ((x[:,None,:]-x[None,:S,:])**2).sum(2)
    return {"linear":k+1,"poly2":(1+k)**2,"poly3":(1+k)**3,
            **{str(b):np.exp(-b*dist)+1 for b in (.25,1.,4.)}}


def select(bank,y):
    # Ridge leave-one-out computed on support only. No query labels here.
    scores,models,tags = [],[],[]
    for tag,k in bank.items():
        for r in R:
            inv = np.linalg.inv(k[:S]+r*np.eye(S))
            a = inv@y
            scores.append(np.mean((a/np.diag(inv)[:,None])**2,axis=0))
            models.append(k[S:]@a)
            tags.append(tag)
    best = np.argmin(scores,axis=0)
    return np.stack(models)[best,:,np.arange(y.shape[1])].T,[tags[i] for i in best]


def panel(x,y,graphs):
    ref = baseline(x)
    predictions = {}
    for name,k in dict(linear={"linear":ref["linear"]},math=ref,
                       **{n:{n:kernels(x,g)} for n,g in graphs.items()},
                       hybrid={**ref,"chain":kernels(x,graphs["chain"])}).items():
        start = perf_counter()
        pred,tags = select(k,y[:S])
        elapsed = perf_counter()-start
        err = np.sqrt(np.mean((pred-y[S:])**2,axis=0))/np.maximum(y[S:].std(0),1e-9)
        predictions[name] = dict(mean=float(err.mean()),median=float(np.median(err)),
                                  errors=err.tolist(),tags=tags,solve=elapsed)
    return predictions


def run():
    banks = fields()
    runs = []
    for seed in (3,17,41):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1,1,(256,3))
        graphs,times = {},{}
        for name in ("chain","flat","shuffle"):
            t = perf_counter()
            nodes = []
            for i,bank in enumerate(banks[:2]):
                y = targets(bank,x)
                if name=="shuffle":
                    y = y[np.random.default_rng(seed+90+i).permutation(len(y))]
                grow(x,y,nodes,np.random.default_rng(seed+100+i),name!="flat")
                if name=="chain" and i==0:
                    graphs["first"] = nodes.copy()
                    z = features(x,nodes)
                    head = np.linalg.lstsq(z,y,rcond=None)[0]
                    before = z@head
            if name=="chain":
                np.testing.assert_allclose(before,features(x,nodes)[:,:16]@head,atol=1e-12)
            graphs[name] = nodes
            times[name] = perf_counter()-t
        graphs["random"] = [(-1,w) for w in rng.normal(size=(24,4))*1.6]
        tests = {}
        for i,k in enumerate(("smooth","rough","space")):
            v = rng.uniform(-1,1,(S+256,3))
            y = geometry(v) if i==2 else targets(banks[i+2],v)
            tests[k] = panel(v,y,graphs)
        runs.append(dict(seed=seed,train=times,graphs={k:[(p,w.tolist()) for p,w in g]
                         for k,g in graphs.items()},tests=tests))
    return dict(banks=banks,runs=runs)


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
