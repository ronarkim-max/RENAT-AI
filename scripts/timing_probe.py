"""Continuous action recurrent pilot. No external model or test-time search."""
import json
from time import perf_counter
import numpy as np
from genesis.nn import TinyNet

GRID = np.linspace(0,1,129)
Q = np.arange(2,129,4)
FIX = np.array([1/6,.5,5/6])
H = 24


def pool(seed,n,kind):
    rng = np.random.default_rng(seed)
    a,b,c,d = rng.uniform(size=(4,n,1))
    t = GRID[None,:]
    if kind == "osc":
        return np.exp(-2*a*t)*np.cos((4+10*b)*t+c*3)
    if kind == "overlap":
        # Fraction of an opaque strip intersecting a translating strip.
        return np.maximum(0,1-np.abs(t-a)/(.08+.4*b))*(.5+.5*c)
    return (.3+.7*c)*np.where(d<.5, np.exp(-(1+10*b)*t),
                               np.tanh((t-a)*(3+21*b)))


def read(f,t):
    i = np.minimum((128*t).astype(int),127)
    j = np.arange(len(t))
    delta = f[j,i+1]-f[j,i]
    return f[j,i]+(128*t-i)*delta,128*delta


def init(seed,branch=False):
    m = TinyNet(0,len(Q),H,seed,dim=H+5)
    m.p.update(policy=np.zeros(H),clock=np.log(FIX/(1-FIX)))
    if branch:
        m.p.update(policy=np.zeros((3,H)),clock=np.zeros(3))
        # Small broken symmetry at the second decision.
        m.p["policy"][1] = -.4*m.p["W1"][:,H+1]
    for key in ("policy","clock"):
        m.m[key] = np.zeros_like(m.p[key])
        m.v[key] = m.m[key].copy()
    return m


def forward(p,f,mode="active"):
    h = np.zeros((len(f),H))
    trace = []
    for k in range(3):
        if mode=="reset":
            h = np.zeros_like(h)
        driver = np.roll(h,1,axis=0) if mode=="swap" else h
        if mode in ("fixed","open"):
            driver = np.zeros_like(h)
        w = p["policy"] if p["policy"].ndim==1 else p["policy"][k]
        t = 1/(1+np.exp(-(driver@w+p["clock"][k])))
        y,s = read(f,t)
        x = np.column_stack((h,t,y,np.broadcast_to(np.eye(3)[k],(len(f),3))))
        h = np.tanh(x@p["W1"].T+p["b1"])
        pred = h@p["W2"].T+p["b2"]
        trace.append((x,h,t,y,s,pred))
    return trace


def objective(p,f,mode):
    trace = forward(p,f,mode)
    g = {k:np.zeros_like(v) for k,v in p.items()}
    dh,loss = 0.,0.
    for k in (2,1,0):
        x,h,t,y,s,pred = trace[k]
        e = pred-f[:,Q]
        w = (.1,.2,.7)[k]
        loss += w*np.mean(e*e)
        de = 2*w*e/e.size
        g["W2"] += de.T@h
        g["b2"] += de.sum(0)
        dz = (dh+de@p["W2"])*(1-h*h)
        g["W1"] += dz.T@x
        g["b1"] += dz.sum(0)
        dx = dz@p["W1"]
        dh = dx[:,:H].copy()
        dt = (dx[:,H]+dx[:,H+1]*s)*t*(1-t)
        if mode!="fixed":
            g["clock"][k] = dt.sum()
        if mode=="active":
            if p["policy"].ndim==1:
                g["policy"] += dt@x[:,:H]
                dh += dt[:,None]*p["policy"]
            else:
                g["policy"][k] += dt@x[:,:H]
                dh += dt[:,None]*p["policy"][k]
    return float(loss),g


def fit(seed,train,mode,branch=False):
    m = init(seed,branch)
    rng = np.random.default_rng(seed)
    for i in range(1400):
        _,g = objective(m.p,train[rng.integers(len(train),size=64)],mode)
        m.adam_step(g,.006 if i<1100 else .001)
    return m.p


def gaussian(mu,cov,t,y):
    # Linear interpolation of empirical covariance and mean.
    i = np.minimum((128*t).astype(int),127)
    u = 128*t-i
    cross = (1-u[...,None])*cov[i]+u[...,None]*cov[i+1]
    rows = np.arange(len(i))[:,None,None]
    k = cross[rows,np.arange(3)[None,:,None],i[:,None,:]]*(1-u[:,None,:])
    k += cross[rows,np.arange(3)[None,:,None],i[:,None,:]+1]*u[:,None,:]
    residual = y-(1-u)*mu[i]-u*mu[i+1]
    alpha = np.linalg.solve(k+1e-5*np.eye(3),residual[...,None])
    return mu[Q]+(cross[:,:,Q].transpose(0,2,1)@alpha).squeeze(-1)


def evaluate(p,f,mode,mu,cov):
    start = perf_counter()
    trace = forward(p,f,mode)
    elapsed = perf_counter()-start
    t,y = [np.stack([v[k] for v in trace],axis=1) for k in (2,3)]
    def error(pred):
        return np.sqrt(np.mean((pred-f[:,Q])**2,axis=1))
    e = error(trace[-1][-1])
    start = perf_counter()
    gp = error(gaussian(mu,cov,t,y))
    gp_time = perf_counter()-start
    ids = [int(e.argmin()),int(e.argmax())]
    return dict(rmse=[float(error(v[-1]).mean()) for v in trace],
                gp=float(gp.mean()), seconds=elapsed,gp_seconds=gp_time,
                delay=float((1+8*t).sum(1).mean()), timing_std=t.std(0).tolist(),
                errors=e.tolist(), gp_errors=gp.tolist(),
                examples=[dict(index=i,t=t[i].tolist(),y=y[i].tolist(),truth=f[i,Q].tolist(),
                               hypotheses=[v[-1][i].tolist() for v in trace]) for i in ids])


def run(branch=False):
    train = pool(2400,4096,"same")
    start = perf_counter()
    mu,cov = train.mean(0),np.cov(train.T)
    cost = perf_counter()-start
    data = {k:pool((2600 if branch else 2500)+i,512,k) for i,k in enumerate(("same","osc","overlap"))}
    runs = []
    for seed in (3,17,41):
        for kind in ("active","open","fixed"):
            start = perf_counter()
            p = fit(seed,train,kind,branch and kind=="active")
            item = dict(seed=seed,kind=kind,train=perf_counter()-start,
                        weights={k:v.tolist() for k,v in p.items()},results={})
            for mode in ([kind,"swap","reset"] if kind=="active" else [kind]):
                item["results"][mode] = {k:evaluate(p,f,mode,mu,cov) for k,f in data.items()}
            runs.append(item)
    return dict(gp_setup=cost,runs=runs)


if __name__=="__main__":
    import sys
    print(json.dumps(run("--branch" in sys.argv),allow_nan=False))
