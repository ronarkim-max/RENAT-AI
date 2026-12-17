"""Post-hoc experience transfer. One extra half-amplitude replay."""
import json
from scripts.active_lag import (np, N, ROWS, TinyNet, devices, logits, products,
                                infer, plan, RULERS, perf_counter)


def shape(x, s):
    return np.tanh(s*x)/np.tanh(s)


def train(seed):
    rng = np.random.default_rng(seed)
    net = TinyNet(1,1,12,seed,dim=2)
    for _ in range(1200):
        s = rng.uniform(.01,4,(128,1))
        x = rng.uniform(-1,1,(128,1))
        r = shape(.25,s)
        _, _, g = net.loss_grad(np.hstack((x,r)), np.zeros(128,int), shape(x,s))
        net.adam_step(g,.008)
    return net


def decode(net, x, r):
    def apply(v):
        a = np.stack((v,np.broadcast_to(r,v.shape)),axis=-1)
        return net.forward(a.reshape(-1,2))[1][:,1].reshape(x.shape)
    return (apply(x)-apply(-x))/2


def trial(sender, receiver, k):
    s, lag = devices(1500+k,N)
    rng = np.random.default_rng(1600+k)
    gain = rng.uniform(.3,1,(N,1))*rng.choice([-1,1],(N,1))
    slope = rng.uniform(.1,4,(N,1))
    def world(x):
        z = products(x)[ROWS,lag]
        return gain*(shape(z,slope) if k==0 else 4*z/(1+3*np.abs(z)))
    start = perf_counter()
    score = logits(sender,s)
    # Same utility as active_lag. No label in selection.
    idx = plan(score)
    j,a = infer(score,world,idx)
    pulse = RULERS[idx]
    half = world(pulse*.5)
    h = products(pulse)[ROWS,j]
    b = np.sum(half*h,axis=1)/np.maximum(1,h.sum(1))
    ratio = np.divide(b,a,out=np.full_like(a,.25),where=a!=0)[:,None]
    query = rng.uniform(-1,1,(N,64))
    x = products(query)[ROWS,j]
    pred = a[:,None]*decode(receiver,x,ratio)
    seconds = perf_counter()-start
    # Matched analytic inversion and out-of-family rational alternative.
    lo,hi = np.full_like(ratio,.00001),np.full_like(ratio,10.)
    for _ in range(30):
        mid = (lo+hi)/2
        mask = shape(.25,mid)<ratio
        lo,hi = np.where(mask,mid,lo),np.where(mask,hi,mid)
    c = (4*ratio-1)/(1-ratio)
    truth = world(query)
    out = dict(seconds=seconds, accuracy=float(np.mean(j==lag)))
    for name,v in dict(binary=x, neural=pred, shuffled=decode(receiver,x,np.roll(ratio,1,0)),
                       analytic=shape(x,mid), rational=x*(1+c)/(1+c*np.abs(x))).items():
        y = v if name=="neural" else v*a[:,None]
        e = np.linalg.norm(y-truth,axis=1)/np.linalg.norm(truth,axis=1)
        out[name] = [float(e.mean()),float(np.quantile(e,.9)),e.round(6).tolist()]
    return out


def run(records):
    results = []
    for row in records:
        sender = TinyNet(2,1,8,dim=2)
        for key,v in row["weights"].items():
            sender.p[key][:] = v
        start = perf_counter()
        net = train(row["seed"])
        results.append(dict(seed=row["seed"],train_seconds=perf_counter()-start,
                            weights={k:v.tolist() for k,v in net.p.items()},
                            tanh=trial(sender,net,0), rational=trial(sender,net,1)))
    return results


if __name__ == "__main__":
    import sys
    with open(sys.argv[1]) as f:
        print(json.dumps(run(json.load(f)),allow_nan=False))
