"""Synthetic interventional identification, CPU only. Run with python -m scripts.contact_design."""
from itertools import product
import json
from time import perf_counter
import numpy as np
from scipy.special import ndtr, softmax, xlogy
from genesis.nn import TinyNet


def circle(n, offset=0):
    t = 2*np.pi*(np.arange(n)+offset)/n
    return np.column_stack((np.cos(t),np.sin(t)))


A = circle(16)
Q = circle(32,.5)
CUT = np.arange(.04,1.25,.08)
SIGMA = .04
BANK = np.array(list(product([0,1],[-1,1],np.linspace(.1,.7,5),[.6,1.,1.4])))


def force(theta, actions, family):
    axis, sign, threshold, gain = theta.T
    angle = axis*np.pi/2 + (.55 if family=="rotated" else 0.)
    parent = np.column_stack((np.cos(angle),np.sin(angle)))
    u = (parent@actions.T)*sign[:,None]
    return gain[:,None]*np.maximum(0,u-threshold[:,None])**(1.7 if family=="power" else 1.)


def likelihood():
    mu = force(BANK,A,"base")
    cdf = ndtr((CUT-mu[...,None])/SIGMA)
    return np.diff(cdf,axis=-1,prepend=0.,append=1.).clip(1e-80)


L = likelihood()
FLAT = L.reshape(len(BANK),-1)
COND = -xlogy(L,L).sum(-1)
PRED = force(BANK,Q,"base")


def information(w):
    # Exact categorical mutual information for quantized observation.
    p = w@FLAT
    return -xlogy(p,p).reshape(len(w),len(A),-1).sum(-1)-w@COND


def draw(seed,n,family):
    rng = np.random.default_rng(seed)
    theta = np.column_stack((rng.integers(2,size=n),rng.choice([-1,1],n),
                             rng.uniform(.1,.7,n),rng.uniform(.6,1.4,n)))
    noisy = force(theta,A,family)[:,None,:]+rng.normal(0,SIGMA,(n,4,1))
    return theta,np.searchsorted(CUT,noisy)


def choose(net,x):
    return net.forward(x)[1][:,:len(A)].argmax(1)


def episode(data,mode,net=None):
    theta,obs = data
    n = len(theta)
    rows = np.arange(n)
    w = np.full((n,len(BANK)),1/len(BANK))
    h = np.zeros((n,8))
    tape,teach,stats = [],[],[]
    rng = np.random.default_rng(999)
    time_policy = 0.
    for t in range(4):
        start = perf_counter()
        if t<2:
            j = np.full(n,[2,10][t])
        elif mode=="fixed":
            j = np.full(n,[6,14][t-2])
        elif mode=="random":
            j = rng.integers(16,size=n)
        elif mode=="axis":
            # Probe both axes in the sign suggested by the diagonal pair.
            j = 4*(t-2)+8*(h[:,0]<h[:,1]).astype(int)
        elif mode=="bayes":
            utility = information(w)
            j = np.round(utility,10).argmax(1)
            teach.append((h.copy(),j))
        else:
            j = choose(net,h if mode=="net" else np.roll(h,1,axis=0))
        time_policy += perf_counter()-start
        y = obs[rows,t,j]
        tape.append(np.column_stack((j,y)))
        if t<2:
            h[:,t] = .08*y
        else:
            h[:,2+3*(t-2):5+3*(t-2)] = np.column_stack((A[j],.08*y))
        w *= L[:,j,y].T
        w /= w.sum(1,keepdims=True)
        stats.append(float(-xlogy(w,w).sum()/n))
    return h,w,np.stack(tape,axis=1),teach,stats,time_policy


def fit(x,y,reg,seed,steps=1200):
    m = TinyNet(16 if reg.shape[1]==1 else 2,reg.shape[1],32,seed,dim=x.shape[1])
    rng = np.random.default_rng(seed)
    for step in range(steps):
        i = rng.integers(len(x),size=128)
        _,_,g = m.loss_grad(x[i],y[i],reg[i],reg_w=8.)
        m.adam_step(g,.008 if step<950 else .002)
    return m


def score(theta,truth,p,pred,family):
    e = np.sqrt(np.mean((pred-truth)**2,axis=1))
    out = dict(rmse=float(e.mean()),errors=e.round(7).tolist(),p90=float(np.quantile(e,.9)))
    if family!="rotated":
        ok = (p>.5)==theta[:,0]
        out.update(accuracy=float(ok.mean()),brier=float(np.mean((p-theta[:,0])**2)),
                   correct=np.packbits(ok).tobytes().hex())
    return out


def evaluate(data,family,mode,policy,decoder):
    theta = data[0]
    truth = force(theta,Q,family)
    start = perf_counter()
    h,w,tape,_,stats,cost = episode(data,mode,policy)
    p = w@BANK[:,0]
    pred = w@PRED
    total = perf_counter()-start
    bayes = score(theta,truth,p,pred,family)
    start = perf_counter()
    latent,v = decoder.forward(h)
    dt = perf_counter()-start
    neural = score(theta,truth,softmax(v[:,:2],axis=1)[:,1],v[:,2:],family)
    out = dict(bayes=bayes,neural=neural,entropy=stats,policy_seconds=cost,
               hybrid_seconds=total,decoder_seconds=dt)
    if mode in ("net","bayes"):
        ids = [int(np.argmin(bayes["errors"])),int(np.argmax(bayes["errors"]))]
        out["traces"] = [dict(index=i,theta=theta[i].tolist(),actions_bins=tape[i].tolist(),
                              posterior=w[i].tolist(),latent=latent[i].tolist()) for i in ids]
    return out


def run():
    train = draw(3300,4096,"base")
    start = perf_counter()
    _,_,_,teach,_,_ = episode(train,"bayes")
    teacher_time = perf_counter()-start
    x,y = (np.concatenate(v) for v in zip(*teach))
    panels = {k:draw(3400+i,512,k) for i,k in enumerate(("base","power","rotated"))}
    result = dict(teacher_seconds=teacher_time,labels=np.bincount(y).tolist(),runs=[])
    for seed in (3,17,41):
        start = perf_counter()
        policy = fit(x,y,np.zeros((len(y),1)),seed)
        elapsed = perf_counter()-start
        start = perf_counter()
        modes = ("net","fixed","random","axis","bayes")
        features = np.concatenate([episode(train,k,policy)[0] for k in modes])
        theta = np.tile(train[0],(len(modes),1))
        decoder = fit(features,theta[:,0].astype(int),force(theta,Q,"base"),seed)
        item = dict(seed=seed,policy_train=elapsed,decoder_setup_fit=perf_counter()-start,
                    weights=[{k:v.tolist() for k,v in m.p.items()} for m in (policy,decoder)])
        item["panels"] = {k:{mode:evaluate(data,k,mode,policy,decoder) for mode in (*modes,"swap")}
                          for k,data in panels.items()}
        result["runs"].append(item)
    return result


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
