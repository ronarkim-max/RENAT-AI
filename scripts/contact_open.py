"""Exploratory widened directional prior. Fresh systems, same intervention budget."""
import json
from scripts.contact_design import (np, A, Q, BANK, PRED, L, force, draw, ndtr, CUT,
                                    SIGMA, xlogy, perf_counter, product)


def bank(wide):
    if not wide:
        return L,PRED
    # 16 normal directions. No test angle supplied.
    b = np.array(list(product(np.arange(8)/4,[-1,1],np.linspace(.1,.7,5),[.6,1.,1.4])))
    c = ndtr((CUT-force(b,A,"base")[...,None])/SIGMA)
    return np.diff(c,axis=-1,prepend=0.,append=1.).clip(1e-80),force(b,Q,"base")


def compare(data,family,wide,adaptive,policy=None,collect=None):
    start = perf_counter()
    likelihood,pred = bank(wide)
    theta,y = data
    n = len(theta)
    rows = np.arange(n)
    w = np.full((n,len(pred)),1/len(pred))
    cond = -xlogy(likelihood,likelihood).sum(-1)
    setup = perf_counter()-start
    start = perf_counter()
    log = []
    h = np.zeros((n,8))
    policy_seconds = 0.
    for k,a in enumerate([2,10,6,14]):
        j = np.full(n,a)
        tick = perf_counter()
        if policy is not None and k>=2:
            j = policy.forward(h)[1][:,:16].argmax(1)
        elif adaptive and k>=2:
            p = w@likelihood.reshape(len(pred),-1)
            info = -xlogy(p,p).reshape(n,len(A),-1).sum(-1)-w@cond
            j = info.round(10).argmax(1)
        policy_seconds += perf_counter()-tick
        if collect is not None and k>=2:
            collect.append((h.copy(),j))
        z = y[rows,k,j]
        if k<2:
            h[:,k] = .08*z
        else:
            h[:,2+3*(k-2):5+3*(k-2)] = np.column_stack((A[j],.08*z))
        log.append(np.stack((j,z),axis=1))
        w *= likelihood[:,j,z].T
        w /= w.sum(1,keepdims=True)
    mu = w@pred
    sd = np.sqrt(np.maximum(0,w@(pred**2)-mu**2))
    seconds = perf_counter()-start
    truth = force(theta,Q,family)
    err = np.sqrt(np.mean((mu-truth)**2,axis=1))
    idx = [int(err.argmin()),int(err.argmax())]
    return dict(policy_seconds=policy_seconds,rmse=float(err.mean()),p90=float(np.quantile(err,.9)),
                spread=float(sd.mean()),seconds=seconds,setup=setup,
                errors=err.tolist(),examples=[dict(index=i,probe=np.stack(log,1)[i].tolist(),
                truth=truth[i].tolist(),pred=mu[i].tolist(),sd=sd[i].tolist()) for i in idx])


def panel(seed,n,family):
    theta,y = draw(seed,n,family)
    if family=="variable":
        rng = np.random.default_rng(seed+10000)
        theta[:,0] = rng.uniform(0,2,len(theta))
        y = np.searchsorted(CUT,force(theta,A,"base")[:,None,:]+
                            rng.normal(0,SIGMA,(len(theta),4,1)))
    return theta,y


def run():
    from scripts.contact_design import fit
    start = perf_counter()
    labels = []
    for i in range(8):
        compare(panel(4000+i,512,"variable"),"variable",True,True,collect=labels)
    x,y = (np.concatenate(v) for v in zip(*labels))
    out = dict(teacher_seconds=perf_counter()-start)
    policies = {}
    for seed in (3,17,41):
        start = perf_counter()
        m = fit(x,y,np.zeros((len(y),1)),seed)
        policies[str(seed)] = m
        out[str(seed)] = dict(seconds=perf_counter()-start,weights={k:v.tolist() for k,v in m.p.items()})
    for i,family in enumerate(("base","power","rotated","variable")):
        theta,y = panel(4100+i,512,family)
        out[family] = {name:compare((theta,y),family,wide,adaptive)
                       for name,wide,adaptive in (("fixed",False,False),("narrow",False,True),
                                                  ("wide_fixed",True,False),("wide",True,True))}
        for name,m in policies.items():
            out[family][name] = compare((theta,y),family,True,False,policy=m)
    return out


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
