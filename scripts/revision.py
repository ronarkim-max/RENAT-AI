"""Frozen prior + learned proposal + sequential predictive checks."""
import json
from time import perf_counter
from scripts.contact_design import (A,Q,BANK,L,SIGMA,CUT,TinyNet,force,draw,np,xlogy)

Z = np.vstack((A,Q))
OLD = force(BANK,Z,"base")
K = np.exp(4*(A@Z.T-1))
INITIAL = [0,8,4,12,2,10]


def world(seed,n,kind):
    rng = np.random.default_rng(seed)
    theta,_ = draw(seed+10000,n,"base")
    truth = force(theta,Z,kind)
    if kind=="dual":
        truth = .6*truth+.65*force(draw(seed+20000,n,"base")[0],Z,"rotated")
    if kind=="box":
        a = rng.uniform(0,np.pi,(n,1))
        angle = a-np.arctan2(Z[:,1],Z[:,0])
        truth = rng.uniform(.12,.48,(n,1))*abs(np.cos(angle))+rng.uniform(.12,.48,(n,1))*abs(np.sin(angle))
    bins = np.searchsorted(CUT,truth[:,:16]+rng.normal(0,SIGMA,(n,16)))
    return truth,bins


def fit(seed):
    rng = np.random.default_rng(5100)
    n = 4096
    # Random smooth fields and known contact experience only.
    v = rng.normal(size=(n,2,6))
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    h = np.tanh((Z@v+rng.uniform(-1,1,(n,1,6)))*rng.uniform(.5,5,(n,1,6)))
    f = np.maximum(0,.15+(h@rng.normal(0,.19,(n,6,1))).squeeze(-1))
    f = np.vstack((f,world(5101,n,"base")[0]))
    m = TinyNet(1,len(Z),64,seed,dim=32)
    for step in range(2200):
        y = f[rng.integers(len(f),size=96)]
        mask = rng.random((len(y),16)).argsort(1)<rng.integers(6,9,(len(y),1))
        b = np.searchsorted(CUT,y[:,:16]+rng.normal(0,SIGMA,mask.shape))
        _,_,g = m.loss_grad(np.column_stack((b*.08*mask,mask)),np.zeros(len(y),int),y)
        m.adam_step(g,.005 if step<1750 else .001)
    return m


def update(state,j,b):
    w,mask,values,surprise = state
    rows = np.arange(len(w))
    w *= L[:,j,b].T
    norm = w.sum(1,keepdims=True)
    surprise -= np.log(norm[:,0])
    w /= norm
    mask[rows,j] = 1
    values[rows,j] = .08*b


def begin(bins):
    n = len(bins)
    state = (np.full((n,len(BANK)),1/len(BANK)),np.zeros((n,16)),np.zeros((n,16)),np.zeros(n))
    for j in INITIAL:
        update(state,np.full(n,j),bins[:,j])
    return state


def indicators(state):
    w,_,_,s = state
    return np.column_stack((s,-xlogy(w,w).sum(1)))


def kernel(mask,y):
    gram = K[:,:16]*mask[:,:,None]*mask[:,None,:]+.04*np.eye(16)
    return np.maximum(0,(np.linalg.solve(gram,y[...,None])[:,:,0]*mask)@K)


def proposal(m,mask,y):
    latent,_ = m.forward(np.column_stack((y,mask)))
    return np.maximum(0,latent@m.p["W2"][1:].T+m.p["b2"][1:])


def episode(m,data,limits,fixed=False):
    truth,bins = data
    start = perf_counter()
    state = begin(bins)
    w,mask,y,_ = state
    scores = indicators(state)
    trigger = scores[:,0]>limits[0]
    rows = np.arange(len(w))
    margin = np.zeros(len(w))
    log = []
    for j0 in (6,14):
        old = w@OLD
        alt = proposal(m,mask,y)
        disagreement = np.abs(alt[:,:16]-old[:,:16])
        j = np.full(len(w),j0) if fixed else np.where(mask,-1,disagreement).argmax(1)
        b = bins[rows,j]
        a,o = alt[rows,j],old[rows,j]
        # Outcomes used for testing the proposal precede its revision.
        margin += (o-.08*b)**2-(a-.08*b)**2
        log.append(np.column_stack((j,b,o,a,margin.copy())))
        update(state,j,b)
    old = w@OLD
    alt = proposal(m,mask,y)
    accept = trigger & (margin>0)
    select = np.where(accept[:,None],alt,old)
    elapsed = perf_counter()-start
    start = perf_counter()
    rbf = kernel(mask,y)
    kernel_time = perf_counter()-start
    def err(f):
        return np.sqrt(np.mean((f[:,16:]-truth[:,16:])**2,axis=1))
    metrics = {k:err(v) for k,v in dict(old=old,net=alt,kernel=rbf,
               gated=np.where(trigger[:,None],alt,old),revised=select).items()}
    out = dict(seconds=elapsed,kernel_seconds=kernel_time,trigger=float(trigger.mean()),
               entropy_alarm=float((scores[:,1]>limits[1]).mean()),accept=float(accept.mean()),
               mean={k:float(v.mean()) for k,v in metrics.items()})
    if not fixed:
        out.update(errors={k:v.tolist() for k,v in metrics.items()},scores=scores.tolist(),
                   initial_bins=bins[:,INITIAL].tolist(),steps=np.stack(log,1).tolist())
    return out


def run():
    calib = indicators(begin(world(5200,2048,"base")[1]))
    limits = np.quantile(calib,.95,axis=0,method="higher")
    data = {k:world(5300+i,512,k) for i,k in enumerate(("base","rotated","dual","box"))}
    result = dict(limits=limits.tolist(),runs=[])
    for seed in (3,17,41):
        start = perf_counter()
        m = fit(seed)
        item = dict(seed=seed,train=perf_counter()-start,
                    weights={k:v.tolist() for k,v in m.p.items()})
        item["panels"] = {k:[episode(m,d,limits,f) for f in (False,True)] for k,d in data.items()}
        result["runs"].append(item)
    return result


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
