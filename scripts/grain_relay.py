"""Calibrate a cross-domain latent link from examples, no authored intent IDs."""
from scripts.grain_source import np,json,sys,parameters,explicit,friction,perf_counter
from scripts.grain_bridge import TinyNet,unit,metric,panels,print_field,vision


def normalize(x,ref):
    return ((x-ref.mean(0))/np.maximum(ref.std(0),1e-7)).clip(-5,5)


def restore(item):
    nets = []
    for w in item["weights"]:
        m = TinyNet(0,6,24,dim=16)
        m.p = {k:np.array(v) for k,v in w.items()}
        nets.append(m)
    return nets


def linear(x,y,seed):
    # Same cosine loss, epochs and examples, direct linear readout with bias.
    x,y = [np.column_stack((z,np.ones(len(z)))) for z in (x,y)]
    rng = np.random.default_rng(seed)
    w = rng.normal(0,.24,(2,17,6))
    m,v = 0.,0.
    for step in range(1,351):
        p,q = x[:80]@w[0],y[:80]@w[1]
        a,b = unit(p),unit(q)
        s = a@b.T/.065
        e = np.exp(s)
        ds = (e/e.sum(1,keepdims=True)+e/e.sum(0)-2*np.eye(80))/.13
        def back(z,h,d):
            f = unit(h)
            return z[:80].T@((d-f*(d*f).sum(1,keepdims=True))/np.linalg.norm(h,axis=1,keepdims=True))
        g = np.stack([back(x,p,ds@b),back(y,q,ds.T@a)])
        m,v = .9*m+.1*g,.999*v+.001*g*g
        w -= (.002 if step<=280 else .0004)*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
    return x@w[0],y@w[1]


def relay(x,y,demos):
    # Only the demonstration prefix supplies pairs. No query statistics.
    a = np.column_stack((x,np.ones(len(x))))
    w = np.linalg.solve(a[:demos].T@a[:demos]+.01*np.eye(a.shape[1]),a[:demos].T@y[:demos])
    return a@w,w


def unseen():
    uv = np.random.default_rng(35001).uniform(-1,1,(40,2))
    x = np.array([explicit(friction(500+i,t,True)) for i,t in enumerate(uv)])
    # Three unannounced changes in the correspondence across modalities.
    a,b = uv.T
    laws = (np.stack((-b,a),1),np.stack((a*b,.8*(a+b)),1),
            np.stack((np.sin(a*2+b),np.cos(b*2-a)),1))
    ys = [np.array([vision(print_field(900+i+100*j,t,True)) for i,t in enumerate(z)])
          for j,z in enumerate(laws)]
    return x,ys,laws


def run(data,log):
    train = data["hand"][:80]
    prints = panels()
    a,b = normalize(data["hand"],train),normalize(prints,prints[:80])
    x,ys,laws = unseen()
    x = normalize(x,train)
    result = []
    for item in log["runs"]:
        if item["source"]!="hand":
            continue
        seed = item["seed"]
        u,v = linear(a,b,seed)
        net,receiver = restore(item)
        src = unit(net.forward(x)[1])
        row = dict(seed=seed,linear=[metric(u[s],v[s]) for s in (slice(80,104),slice(104,128))],
                   transfer=[])
        for j,readings in enumerate(ys):
            y = normalize(readings,prints[:80])
            code = unit(receiver.forward(y)[1])
            z = dict(frozen=metric(src[16:],code[16:]))
            for n in (4,8,16):
                pred,w = relay(src,code,n)
                ref,_ = relay(x,y,n)
                wrong,_ = relay(src,np.roll(code[:n],1,0),n)
                z[str(n)] = dict(neural=metric(pred[16:],code[16:]),raw=metric(ref[16:],y[16:]),
                                 swapped=metric(wrong[16:],code[16:]))
                if n==16 and seed==3:
                    z["map"] = w.tolist()
                    z["picks"] = (unit(pred[16:])@code[16:].T).argmax(1).tolist()
            row["transfer"].append(z)
        result.append(row)
    return result


if __name__=="__main__":
    with np.load(sys.argv[1],allow_pickle=False) as data,open(sys.argv[2]) as f:
        print(json.dumps(run(data,json.load(f)),allow_nan=False))
