"""Transfer a spatial demonstration into three novel movement responses."""
import re
import numpy as np
from genesis.nn import TinyNet

FPS = 24
N = 288
KEY = "ADCBXADCBXCB"
NEW = "CABDXADC"


def parse(text,factor=False):
    lines = [s.strip() for s in text.replace("[end of text]","").splitlines() if s.strip()]
    if not factor:
        if len(lines)!=len(KEY):
            raise ValueError("missing response")
        return "".join(s if s in list("ABCDX") else "!" for s in lines)
    codes = {"+0":"A","+1":"B","-0":"C","-1":"D","??":"X"}
    out = ["!"]*20
    seen = set()
    for line in lines:
        m = re.fullmatch(r"(\d+)[.)]?\s*([+-][01]|\?\?)",line)
        if m:
            i = int(m[1])-1
            if 0<=i<20:
                out[i] = "!" if i in seen else codes[m[2]]
                seen.add(i)
    return "".join(out)


def gesture(t,k):
    # New deterministic spatial demonstrations, no sound or live tracking.
    a = 2*np.pi*t/12
    return (.50+.30*np.sin(2*a-.8)+.14*np.cos(5*a),
            .5+.38*np.tanh(2*np.sin(3*a+.15))+.06*np.cos(7*a),
            .46+.44*np.sin(a+.1)*np.cos(4*a))[k]


def sense(x,seed,noise):
    # Sensor: unordered 2D point set with translation and distractors.
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi,np.pi,(len(x),96))
    r = .22+.6*x[:,None]+rng.normal(0,.018,angle.shape)
    distract = rng.random(r.shape)<noise
    r[distract] = rng.uniform(.05,1.25,distract.sum())
    xy = r[:,:,None]*np.stack((np.cos(angle),np.sin(angle)),axis=2)
    return xy+rng.uniform(-.3,.3,(len(x),1,2))


def encode(points):
    centered = points-points.mean(1,keepdims=True)
    r = np.linalg.norm(centered,axis=2)
    return np.quantile(r,np.arange(1,10)/10,axis=1).T


def train():
    y = np.random.default_rng(7101).uniform(0,1,3072)
    x = encode(sense(y,7102,.12))
    g = np.random.default_rng(7103)
    net = TinyNet(1,1,12,7104,dim=9)
    for step in range(700):
        i = g.integers(len(y),size=64)
        _,_,grad = net.loss_grad(x[i],np.zeros(64,int),y[i,None])
        net.adam_step(grad,.006 if step<550 else .001)
    return net


def transfer(x,code):
    if code not in list("ABCD"):
        raise ValueError("unresolved gesture")
    a = x if code in "AB" else 1-x
    return np.r_[np.full(FPS//2,a[0]),a[:-FPS//2]] if code in "BD" else a.copy()


def observe(net,k):
    y = gesture(np.arange(N)/FPS,k)
    x = encode(sense(y,7200+k,(.04,.17,.28)[k]))
    pred = net.forward(x)[1][:,1].clip(0,1)
    baseline = ((x[:,4]-.22)/.6).clip(0,1)
    return y,pred,baseline
