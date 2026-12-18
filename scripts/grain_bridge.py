"""Paired materials. No generator coordinates are passed to either tower."""
from scripts.grain_source import np,parameters,json,sys,perf_counter
from genesis.nn import TinyNet


def print_field(i,uv,shift=False):
    rng = np.random.default_rng(30000+i)
    white = rng.uniform(-1,1,(128,128)) if shift else rng.normal(size=(128,128))
    u,v = np.fft.fftfreq(128)[:,None],np.fft.fftfreq(128)[None,:]
    scale = .066*2.6**np.array(uv)
    filt = np.exp(-.5*((u/scale[0])**2+(v/scale[1])**2))
    y = np.fft.ifft2(np.fft.fft2(white)*filt).real
    return np.tanh((1.9 if shift else 1.15)*y/y.std())


def vision(y):
    return np.array([np.mean(y*np.roll(y,d,axis=ax)) for ax in (0,1)
                     for d in (1,2,3,4,5,7,9,12)])/np.mean(y*y)


def panels(angle=0.):
    r = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    return np.array([vision(print_field(i+1000*int(angle!=0),p,i>=104))
                     for i,p in enumerate(parameters()@r)])


def standard(x):
    return ((x-x[:80].mean(0))/np.maximum(x[:80].std(0),1e-7)).clip(-5,5)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)


def grad(net,x,h,y,dy):
    v = unit(y)
    g = (dy-v*(dy*v).sum(1,keepdims=True))/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-9)
    dh = (g@net.p["W2"])*(1-h*h)
    return dict(W1=dh.T@x,b1=dh.sum(0),W2=g.T@h,b2=g.sum(0))


def loss(a,b,x,y):
    ha,p = a.forward(x)
    hb,q = b.forward(y)
    u,v = unit(p),unit(q)
    s = u@v.T/.065
    def ce(m):
        z = np.exp(m-m.max(1,keepdims=True))
        t = z/z.sum(1,keepdims=True)
        return -np.log(t.diagonal()).mean(),(t-np.eye(len(t)))/len(t)
    left,l = ce(s)
    right,r = ce(s.T)
    ds = (l+r.T)/.13
    return (left+right)/2,grad(a,x,ha,p,ds@v),grad(b,y,hb,q,ds.T@u)


def fit(x,y,seed):
    a,b = [TinyNet(0,6,24,seed+offset,dim=d.shape[1]) for offset,d in enumerate((x,y))]
    for step in range(350):
        _,ga,gb = loss(a,b,x[:80],y[:80])
        for net,g in ((a,ga),(b,gb)):
            net.adam_step(g,.002 if step<280 else .0004)
    return a,b


def metric(a,b):
    s = unit(a)@unit(b).T
    ranks = 1+(s>=np.diag(s)[:,None]).sum(1)-1
    return dict(hit=int((ranks==1).sum()),median=float(np.median(ranks)),ranks=ranks.tolist())


def ridge(x,y):
    scale = x.shape[1]
    return x@x[:80].T@np.linalg.solve(x[:80]@x[:80].T+.05*scale*np.eye(80),y[:80])


def run(data):
    image = standard(panels())
    results = dict(teacher_seconds=float(data["seconds"]),load=float(data["loaded"]),runs=[])
    for key in ("hand","pooled","projected"):
        x = standard(data[key].astype(float))
        linear = ridge(x,image)
        for seed in (3,17,41):
            start = perf_counter()
            a,b = fit(x,image,seed)
            elapsed = perf_counter()-start
            u,v = a.forward(x)[1],b.forward(image)[1]
            item = dict(source=key,seed=seed,seconds=elapsed,
                        params=sum(t.size for m in (a,b) for t in m.p.values()))
            if key=="hand":
                item["weights"] = [{k:t.tolist() for k,t in m.p.items()} for m in (a,b)]
            for name,s in (("same",slice(80,104)),("shift",slice(104,128))):
                item[name] = dict(neural=metric(u[s],v[s]),ridge=metric(linear[s],image[s]),
                                  swap=metric(np.roll(u[s],1,0),v[s]))
            results["runs"].append(item)
    return results


if __name__=="__main__":
    with np.load(sys.argv[1],allow_pickle=False) as data:
        print(json.dumps(run(data),allow_nan=False))
