"""Exploratory transfer on 24 fresh supports and 24 queries per relation."""
from scripts.grain_relay import (np,sys,json,normalize,restore,panels,explicit,friction,
                                vision,print_field,unit,metric,relay)
from scripts.grow_transfer import select,S


def bank(z):
    d = z@z[:S].T/z.shape[1]
    dist = np.maximum(0,(z*z).mean(1)[:,None]+(z[:S]*z[:S]).mean(1)-2*d)
    return {"linear":d+1,"square":(d+1)**2,"cubic":(d+1)**3,
            "broad":np.exp(-.25*dist)+1,"local":np.exp(-dist)+1}


def generate():
    rng = np.random.default_rng(43001)
    uv = rng.uniform(-1,1,(48,2))
    x = np.array([explicit(friction(2400+i,u,True)) for i,u in enumerate(uv)])
    a,b = uv.T
    # An extra mapping sampled from a random neural field. No functional label
    # or generator coordinates at learning time.
    h = np.tanh(uv@rng.normal(size=(2,7))+rng.normal(size=7)*.4)
    laws = (np.stack((-b,a),1),np.stack((a*b,.8*(a+b)),1),
            np.stack((np.sin(a*2+b),np.cos(b*2-a)),1),
            np.tanh(h@rng.normal(size=(7,2))*.6))
    ys = [np.array([vision(print_field(5000+i+100*j,t,True)) for i,t in enumerate(z)])
          for j,z in enumerate(laws)]
    return x,ys,laws


def run(data,log):
    x,ys,_ = generate()
    x = normalize(x,data["hand"][:80])
    prints = panels()[:80]
    pairs = [restore(m) for m in log["runs"] if m["source"]=="hand"]
    source = np.concatenate([unit(a.forward(x)[1]) for a,_ in pairs],axis=1)
    result = []
    for y in ys:
        y = normalize(y,prints)
        dest = np.concatenate([unit(b.forward(y)[1]) for _,b in pairs],axis=1)
        row = {}
        for key,src,tgt in (("raw",x,y),("latent",source,dest),
                           ("fused",np.column_stack((x,source*2.45)),np.column_stack((y,dest*2.45)))):
            z,_ = relay(src,tgt,S)
            pred,tags = select(bank(src),tgt[:S])
            row[key] = dict(affine=metric(z[S:],tgt[S:]),adaptive=metric(pred,tgt[S:]),
                            choices=tags,picks=(unit(pred)@unit(tgt[S:]).T).argmax(1).tolist())
        result.append(row)
    return result


if __name__=="__main__":
    with np.load(sys.argv[1],allow_pickle=False) as data,open(sys.argv[2]) as f:
        print(json.dumps(run(data,json.load(f)),allow_nan=False))
