"""CPU-only development experiment. python -m scripts.response_study NEW_DIR"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import lfilter

from genesis.nn import TinyNet
from genesis.response_operator import ResponseOperator

L, T = 16, 64
SPLITS = {"train":710, "same":711, "motion":712, "nonlinearity":713, "reversed":714}
SEEDS = [3, 17, 41]


def sample(name, n):
    rng = np.random.default_rng(SPLITS[name])
    t = np.arange(L)
    r, xs, ys = [], [], []
    for _ in range(n):
        x = rng.uniform(-1, 1, T)
        if name == "motion":
            x = np.tanh(2*lfilter(np.ones(5)/5, [1.], x))
        bank = []
        for _ in range(2):
            freq = rng.uniform(.24, .4) if name == "motion" else rng.uniform(.015, .19)
            h = np.exp(-t/rng.uniform(3, 14))*np.cos(t*freq*2*np.pi+rng.uniform(-np.pi, np.pi))
            h *= rng.uniform(.35, .85)/np.linalg.norm(h)
            bank.append((h, rng.uniform(.4, 3.5)))

        def device(v):
            activation = np.arctan if name == "nonlinearity" else np.tanh
            if name == "reversed":
                return sum(activation(s*lfilter(h, [1.], v)) for h,s in bank)
            return sum(lfilter(h, [1.], activation(s*v)) for h,s in bank)

        impulse = np.zeros(L)
        impulse[0] = 1.
        r.append(np.stack([device(impulse*.5), device(impulse)], axis=1))
        xs.append(x)
        ys.append(device(x))
    return np.array(r), np.array(xs), np.array(ys)


def history(x):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0,0),(L-1,0))), L, axis=1)[:, :, ::-1]


def polynomial(r, x):
    h = history(x)
    return np.concatenate([np.einsum("btl,blc->btc", h**power, r) for power in (1,3,5,7)], axis=2)


def metric(y, pred):
    errors = np.linalg.norm(y-pred, axis=1)/np.maximum(1e-9, np.linalg.norm(y, axis=1))
    return dict(median=float(np.median(errors)), p90=float(np.quantile(errors, .9)),
                devices=np.round(errors, 8).tolist())


def baselines(r, x, y, coef):
    h = history(x)
    linear = np.einsum("btl,bl->bt", h, r[:,:,1])
    upper = np.sign(h)*np.maximum(0, 2*np.abs(h)-1)
    interp = np.einsum("btl,bl->bt", 2*(h-upper), r[:,:,0])+np.einsum("btl,bl->bt", upper, r[:,:,1])
    return dict(linear=metric(y,linear), interpolation=metric(y,interp),
                polynomial=metric(y,polynomial(r,x) @ coef))


def fit(data, seed):
    r, x, y = data
    h = history(x)
    model = ResponseOperator(seed)
    # One unused classification logit keeps the existing TinyNet loss intact.
    base = TinyNet(1, 1, 9, seed, dim=L*3)
    rng = np.random.default_rng(seed)
    seconds = [0.,0.]
    for step in range(1800):
        i = rng.integers(0, len(x), 64)
        j = rng.integers(0, T, 64)
        a, b, target = r[i], h[i,j], y[i,j]
        lr = .006 if step < 1350 else .001
        start = time.perf_counter()
        loss, ga, gb = model.loss_grad(a,b,target)
        model.sender.adam_step(ga, lr)
        model.receiver.adam_step(gb, lr)
        seconds[0] += time.perf_counter()-start
        start = time.perf_counter()
        _, _, g = base.loss_grad(np.column_stack([a.reshape(len(a),-1), b]),
                                 np.zeros(len(a),int), target[:,None])
        base.adam_step(g,lr)
        seconds[1] += time.perf_counter()-start
    return model, base, seconds


def compare(model, base, packed, r, x, y):
    z = model.encode(r)
    p = model.respond(z,x)
    blank = model.respond(np.zeros_like(z),x)
    wrong = model.respond(np.roll(z,1,axis=0),x)
    q = packed.respond(packed.encode(r),x)
    flat = np.column_stack([np.repeat(r.reshape(len(r),-1),T,axis=0), history(x).reshape(-1,L)])
    control = base.forward(flat)[1][:,1].reshape(y.shape)
    return {k:metric(y,v) for k,v in dict(operator=p, swapped=wrong, zero=blank, quantized=q, mlp=control).items()}


def run(out):
    out.mkdir(exist_ok=False)
    panels = {k:sample(k,384 if k == "train" else 128) for k in SPLITS}
    train = panels.pop("train")
    hashes = {k:[hashlib.sha256(a.tobytes()).hexdigest() for a in r]
              for k,(r,_,_) in dict(train=train, **panels).items()}
    assert len(set(sum(hashes.values(),[]))) == 896
    design = polynomial(*train[:2]).reshape(-1,8)
    coef = np.linalg.lstsq(design,train[2].ravel(),rcond=None)[0]
    ref = {k:baselines(*d,coef) for k,d in panels.items()}
    summary = dict(numpy=np.__version__, scipy=scipy.__version__, probes=hashes,
                   least_squares=coef.tolist(), reference=ref, runs=[])
    for seed in SEEDS:
        model, base, seconds = fit(train,seed)
        payload = model.pack()
        path = out/f"seed-{seed}.json"
        path.write_bytes(json.dumps(payload,separators=(",",":"),allow_nan=False).encode())
        packed = ResponseOperator.unpack(json.loads(path.read_bytes()))
        count = sum(v.size for net in (model.sender, model.receiver) for v in net.p.values())
        results = {k:compare(model,base,packed,*d) for k,d in panels.items()}
        m = results["motion"]
        err = m["operator"]["median"]
        passed = (count <= 512 and err <= .50*m["mlp"]["median"]
                  and err <= .90*ref["motion"]["interpolation"]["median"] and err <= .50*m["swapped"]["median"])
        summary["runs"].append(dict(seed=seed, seconds=seconds, parameters=count,
             mlp_parameters=sum(v.size for v in base.p.values()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             results=results, passed=passed))
        print(seed, passed, seconds, flush=True)
        for k,v in results.items():
            print(k,{key:round(val["median"],5) for key,val in {**ref[k],**v}.items()},flush=True)
    summary["met"] = all(x["passed"] for x in summary["runs"])
    (out/"results.json").write_bytes(json.dumps(summary,allow_nan=False,indent=1).encode()+b"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
