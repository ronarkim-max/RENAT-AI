"""Synthetic two-sensor active identification. Run as python -m scripts.active_lag."""
from itertools import combinations
from time import perf_counter
import json
import numpy as np
from genesis.nn import TinyNet

N = 512
ROWS = np.arange(N)
D = np.arange(1, 9)
RULERS = np.zeros((56, 9))
for i, marks in enumerate(combinations(D, 3)):
    RULERS[i, [0, *marks]] = 1


def products(x):
    return np.stack([x*np.pad(x[:, :-d], ((0,0),(d,0))) for d in D], axis=1)


def devices(seed, n, blind=False):
    rng = np.random.default_rng(seed)
    lag = rng.integers(8, size=n)
    sensor = rng.normal(size=(n,8,2))
    angle = rng.uniform(0, 2*np.pi, n)
    cue = rng.integers(8, size=n) if blind else lag
    sensor[np.arange(n), cue] += 2*np.column_stack((np.cos(angle),np.sin(angle)))
    return sensor, lag


def fit(seed):
    s, y = devices(1200, 4096)
    model = TinyNet(2, 1, 8, seed, dim=2)
    rng = np.random.default_rng(seed)
    for _ in range(900):
        i = rng.integers(len(y), size=128)
        j = rng.integers(8, size=128)
        j[:64] = y[i[:64]]
        _, _, g = model.loss_grad(s[i,j], (j == y[i]).astype(int), np.zeros((128,1)))
        model.adam_step(g, .01)
    return model


def logits(model, s):
    v = model.forward(s.reshape(-1,2))[1]
    return (v[:,1]-v[:,0]).reshape(-1,8)


def effect(x, lag, gain, family):
    z = products(x)[ROWS,lag]
    if family == "alpha":
        # Source over destination alpha minus their isolated sum.
        back = np.stack([np.pad(x[:, :-d], ((0,0),(d,0))) for d in D], axis=1)[ROWS,lag]
        return (x+(1-x)*back)-(x+back)
    if family == "sat":
        z = np.tanh(3*z)/np.tanh(3.)
    return gain[:,None]*z


def infer(scores, observe, ruler=None):
    state = scores.copy()
    found = np.zeros(N)
    if ruler is None:
        winner = np.full(N,-1)
        for _ in range(2):
            j = state.argmax(1)
            x = np.zeros((N,9))
            x[:,0] = x[ROWS,j+1] = 1
            response = observe(x)
            a = response[ROWS,j+1]
            hit = np.abs(a) > 1e-8
            found[hit] = a[hit]
            state[ROWS,j] = -np.inf
            winner[hit] = j[hit]
        return np.where(winner>=0,winner,state.argmax(1)), found
    x = RULERS[ruler]
    y = observe(x)
    design = products(x)
    denom = np.sum(design**2, axis=2)
    coef = np.sum(design*y[:,None], axis=2)/np.maximum(1,denom)
    err = np.sum((design*coef[:,:,None]-y[:,None])**2, axis=2)
    possible = (err < 1e-12) & ((denom == 0) | (np.abs(coef)>1e-8))
    j = np.where(possible,state,-np.inf).argmax(1)
    return j, coef[ROWS,j]


def plan(score):
    patterns = products(RULERS)
    mass = np.exp(score-score.max(1,keepdims=True))
    utility = np.zeros((len(score),len(patterns)))
    for i, p in enumerate(patterns):
        for v in np.unique(p,axis=0):
            if v.any():
                utility[:,i] += mass[:,(p==v).all(1)].max(1)
    return utility.argmax(1)


def evaluate(model, seed, family):
    s, lag = devices(seed, N, family == "blind")
    rng = np.random.default_rng(seed+100)
    gain = rng.choice([-1.,1.], N)*rng.uniform(.3,1.,N)
    query = rng.uniform(0 if family=="alpha" else -1,1,(N,64))
    truth = effect(query,lag,gain,family)
    energy = np.linalg.norm(s,axis=2)
    obs = lambda x: effect(x,lag,gain,family)
    results = {}
    for mode in ("fixed","shuffle","net","energy","ruler","net_ruler","bayes_ruler"):
        start = perf_counter()
        ruler = None
        score = np.zeros_like(energy)
        if mode in ("net","shuffle","net_ruler"):
            score = logits(model,s)
            if mode=="shuffle":
                score = np.roll(score,1,axis=0)
        if mode in ("energy","bayes_ruler"):
            score = np.log(np.i0(2*np.linalg.norm(s,axis=2)))
        if mode=="ruler":
            ruler = np.full(N, list(combinations(D,3)).index((1,4,6)))
        elif mode.endswith("_ruler"):
            # Expected identifiable mass: one MAP guess per distinct nonzero trace.
            ruler = plan(score)
        first = score.argmax(1)
        j, a = infer(score,obs,ruler)
        latent = np.eye(8)[j]*a[:,None]
        pred = np.einsum("bd,bdt->bt",latent,products(query))
        elapsed = perf_counter()-start
        e = np.linalg.norm(pred-truth,axis=1)/np.linalg.norm(truth,axis=1)
        results[mode] = dict(seconds=elapsed, prior=float(np.mean(first==lag)),
                             accuracy=float(np.mean(j==lag)), resolved=float(np.mean(a!=0)),
                             mean_error=float(e.mean()), p90=float(np.quantile(e,.9)),
                             correct=np.packbits(j==lag).tobytes().hex(), errors=e.round(6).tolist())
    return results


def run():
    runs = []
    for seed in (3,17,41):
        start = perf_counter()
        m = fit(seed)
        runs.append(dict(seed=seed, train_seconds=perf_counter()-start,
                         parameters=sum(x.size for x in m.p.values()),
                         weights={k:v.tolist() for k,v in m.p.items()},
                         panels={k:evaluate(m,1300+i,k) for i,k in
                                 enumerate(("product","sat","blind","alpha"))}))
    return runs


if __name__ == "__main__":
    print(json.dumps(run(),allow_nan=False))
