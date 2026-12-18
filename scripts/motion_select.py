"""Exploratory motion retargeting. Independent simulation-only intervention cache."""
import json
from time import perf_counter
from scripts.blind_transfer import (np,assets,fit,extend,probes,measure,estimates,
                                    corpus,targets,DT,S)


class OnDemand:
    def __init__(self,n,observe):
        self.c = np.zeros((n,2))
        self.known = np.zeros((n,2),bool)
        self.observe = observe

    def __call__(self,f,v):
        state = v[:,:2]
        for i,k in np.argwhere((np.abs(state)>1)&~self.known):
            q = probes()[4*k:4*k+4]
            a,b,c,d = self.observe(i,q)[:,k]
            self.c[i,k] = -(b-a+d-c)/8
            self.known[i,k] = True
        return extend(f,self.c)(v)


def gestures(t):
    # Six non-musical motion controls including mirror and reversal.
    smooth = t*t*(3-2*t)
    return np.array([2*smooth-1,1-2*smooth,np.tanh(12*(t-.35)),
                     np.tanh(12*(.65-t)),8*t*(1-t)-1,1-8*t*(1-t)])


def reference(laws,controls):
    n = len(laws)
    state = np.tile([.1,.11],(len(controls),n,1))
    trace = []
    for a in controls.T:
        for j,law in enumerate(laws):
            v = np.column_stack((state[:,j],a))
            state[:,j] += DT*law["scale"]*targets(law["f"],v)
        trace.append(state.copy())
    return np.array(trace)


def forecast(controls,n,model):
    state = np.tile([.1,.11],(len(controls),n,1))
    trace = []
    for a in controls.T:
        for j,b in enumerate(a):
            v = np.column_stack((state[j],np.full(n,b)))
            state[j] += DT*model(v)
        trace.append(state.copy())
    return np.array(trace)


def score(truth,pred,target):
    def cost(curves):
        return np.sqrt(np.mean((curves-target[:,None])**2,axis=(0,3)))
    true = cost(truth)
    picked = cost(pred).argmin(0)
    regret = true[picked,np.arange(len(picked))]-true.min(0)
    span = true.max(0)-true.min(0)
    valid = span>1e-4
    r = regret[valid]/span[valid]
    return dict(informative=int(valid.sum()),exact=float(np.mean(regret[valid]<1e-8)),
                normalized=float(r.mean()),mean=float(regret.mean()),span=span.tolist(),
                picked=picked.tolist(),regret=regret.tolist(),
                random_normalized=float(np.mean(((true.mean(0)-true.min(0))/np.maximum(span,1e-9))[valid])))


def run():
    laws = corpus(10201,48)
    n = len(laws)
    graph,c = assets()
    x = np.random.default_rng(10202).uniform(-1,1,(S,3))
    y = measure(laws,x)
    t = np.linspace(0,1,300)
    controls = gestures(t)
    start = perf_counter()
    truth = reference(laws,controls)
    result = dict(reference_seconds=perf_counter()-start)
    # Predefined two-axis curved stroke. No oracle-selected target.
    target = np.column_stack((.1+.8*t,.11+2*t*(1-t)))[:,None,:]
    def observe(i,q):
        return measure([laws[i]],q)
    for name in ("poly","mix","scipy"):
        start = perf_counter()
        f = fit(name,x,y,graph,c)
        init = perf_counter()-start
        cache = OnDemand(n,observe)
        start = perf_counter()
        pred = forecast(controls,n,lambda v:cache(f,v))
        elapsed = perf_counter()-start
        far = measure(laws,probes())
        rates = estimates(x,y,far)
        start = perf_counter()
        full = forecast(controls,n,extend(f,rates["paired"]))
        eager = perf_counter()-start
        np.testing.assert_allclose(pred,full,rtol=0,atol=1e-12)
        local = forecast(controls,n,extend(f,rates["local"]))
        result[name] = dict(fit=init,lazy_seconds=elapsed,eager_forecast=eager,
                            axes=int(cache.known.sum()),mask=cache.known.tolist(),
                            paired=score(truth,pred,target),local=score(truth,local,target))
    return result


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
