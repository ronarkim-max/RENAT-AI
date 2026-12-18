"""Exploratory fresh panel. Grow continuous radial terms until residuals are small."""
import json
import sys
from scripts.revision import (np,A,Z,OLD,INITIAL,begin,indicators,update,world,kernel,
                              proposal,TinyNet,perf_counter)
from scripts.contact_design import L,PRED,draw


def grow(mask,y,hint):
    n = len(mask)
    b = np.zeros((n,0,len(Z)))
    pred = np.zeros((n,len(Z)))
    count = np.zeros(n,int)
    rows = np.arange(n)
    centers = []
    for _ in range(8):
        residual = mask*(y-pred[:,:16])
        live = np.max(abs(residual),axis=1)>.075
        if not live.any():
            break
        # Each new center is a continuous combination of nearby directions.
        i = abs(residual).argmax(1)
        diff = np.where(mask>0,residual,hint[:,:16]-pred[:,:16]) if hint is not None else residual
        u = (np.maximum(0,diff*np.sign(residual[rows,i,None]))*np.exp(7*(A[i]@A.T-1)))@A
        u = u/np.maximum(1e-10,np.linalg.norm(u,axis=1,keepdims=True))
        centers.append(u*live[:,None])
        atom = np.exp(4*(u@Z.T-1))*live[:,None]
        b = np.concatenate((b,atom[:,None,:]),axis=1)
        x = b[:,:,:16]*mask[:,None,:]
        coef = np.linalg.solve(x@x.transpose(0,2,1)+.015*np.eye(len(centers)),x@y[:,:,None])
        pred = (b.transpose(0,2,1)@coef)[:,:,0]
        count += live
    if not centers:
        return pred,count,[[] for _ in rows]
    return np.maximum(0,pred),count,np.concatenate((np.stack(centers,1),coef),2)


def audit(model,truth,bins,cut):
    state = begin(bins)
    w,mask,y,_ = state
    alarm = indicators(state)[:,0]>cut
    for j in (6,14):
        update(state,np.full(len(w),j),bins[:,j])
    old = w@OLD
    hint = proposal(model,mask,y)
    a = perf_counter()
    fit,count,terms = grow(mask,y,hint)
    elapsed = perf_counter()-a
    plain = grow(mask,y,None)[0]
    k = kernel(mask,y)
    out = dict(seconds=elapsed,terms=float(count.mean()),results={})
    for key,val in dict(old=old,net=hint,rbf=k,plain=plain,grow=fit).items():
        pred = np.where(alarm[:,None],val,old)
        e = np.sqrt(np.mean((pred[:,16:]-truth[:,16:])**2,axis=1))
        out["results"][key] = [float(e.mean()),float(np.quantile(e,.9)),e.tolist()]
    out["examples"] = [dict(index=int(i),bins=bins[i,INITIAL+[6,14]].tolist(),
                            alarm=bool(alarm[i]),terms=np.asarray(terms[i]).tolist())
                       for i in (e.argmin(),e.argmax())]
    return out


def restore(weights):
    m = TinyNet(1,1,1,dim=1)
    m.p = {k:np.array(v) for k,v in weights.items()}
    return m


def benchmark(weights):
    start = perf_counter()
    policy,decoder = map(restore,weights)
    setup = perf_counter()-start
    theta,obs = draw(6900,512,"base")
    rows = np.arange(len(theta))
    def run(kind):
        use_table = kind!="direct"
        h = np.zeros((len(rows),8))
        if use_table:
            w = np.full((len(rows),60),1/60)
        for t in range(4):
            if t<2:
                j = np.full(len(rows),[2,10][t])
            elif kind=="axis":
                j = 4*(t-2)+8*(h[:,0]<h[:,1]).astype(int)
            else:
                j = policy.forward(h)[1][:,:16].argmax(1)
            z = obs[rows,t,j]
            if use_table:
                w *= L[:,j,z].T
                w /= w.sum(1,keepdims=True)
            if t<2:
                h[:,t] = .08*z
            else:
                h[:,2+3*(t-2):5+3*(t-2)] = np.column_stack((A[j],.08*z))
        return w@PRED if use_table else decoder.forward(h)[1][:,2:]
    from scripts.contact_design import force,Q
    truth = force(theta,Q,"base")
    out = dict(setup=setup)
    for kind in ("axis","policy","direct"):
        times = []
        for _ in range(21):
            start = perf_counter()
            pred = run(kind)
            times.append(perf_counter()-start)
        out[kind] = dict(times=times[1:],median=float(np.median(times[1:])),
                         rmse=float(np.linalg.norm(pred-truth,axis=1).mean()/np.sqrt(32)))
    return out


if __name__=="__main__":
    with open(sys.argv[1]) as f:
        r = json.load(f)
    with open(sys.argv[2]) as f:
        out = dict(cost=benchmark(json.load(f)["runs"][0]["weights"]))
    for i,k in enumerate(("base","rotated","dual","box")):
        out[k] = audit(restore(r["runs"][0]["weights"]),*world(6300+i,512,k),r["limits"][0])
    print(json.dumps(out,allow_nan=False))
