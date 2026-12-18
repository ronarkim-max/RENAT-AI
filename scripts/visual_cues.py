"""Visual-only review moments. All times zero-based. No media export."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from genesis.nn import TinyNet

STUDIES = ("pilot01/calibration","pilot01/0-A","pilot01/3-A",
           "relief01/pigment-before","relief02/salt-before","relief02/eclipse-before")
CAL = "40dc6cb2ba028d46761a29e8330242cd1a96b1a53715e1e940807bd0f3176956"


def read_pixels(folder):
    path = folder/"screen.rgb"
    rgb = path.read_bytes()
    digest = hashlib.sha256(rgb).hexdigest()
    receipt = json.loads((folder/"observation.json").read_bytes())
    if digest != receipt["media"]["rgb"]:
        raise ValueError("render receipt mismatch")
    return np.frombuffer(rgb,dtype=np.uint8).reshape(-1,160,160,3),digest


def commands(folder,n):
    verify_text(folder,"score")
    s = (folder/"score.act").read_text(encoding="utf8")
    tokens = re.search(r'^gesture = steps\(values="([^"]+)"',s,re.M)[1].split()
    if len(tokens)!=n:
        raise ValueError("frame clock mismatch")
    flag = np.array([v!="-" for v in tokens])
    return np.min(abs(np.arange(n)[:,None]-np.flatnonzero(flag)),axis=1)


def verify_text(folder,name):
    receipt = json.loads((folder/"observation.json").read_bytes())
    if hashlib.sha256((folder/(name+".act")).read_bytes()).hexdigest()!=receipt["media"][name]:
        raise ValueError("unbound "+name)


def adjacent(rgb):
    # Only raw RGB travels to the local filter. No decoder, audio or file URL.
    graph = ("format=yuv420p,split[a][b];[a]trim=end_frame="+str(len(rgb)-1)+
             ",setpts=PTS-STARTPTS[prev];[b]trim=start_frame=1,setpts=PTS-STARTPTS[now];"
             "[prev][now]libvmaf=model=version=vmaf_v0.6.1:n_threads=1:log_fmt=json:log_path=score.json")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg","-v","error","-threads","1","-filter_complex_threads","1",
                        "-f","rawvideo","-pix_fmt","rgb24","-s","160x160","-r","24",
                        "-i","pipe:0","-filter_complex",graph,"-f","null","-"],
                       input=rgb.tobytes(),cwd=tmp,check=True,timeout=50)
        scores = json.loads((Path(tmp)/"score.json").read_bytes())["frames"]
    if len(scores)!=len(rgb)-1:
        raise ValueError("unexpected VMAF length")
    return np.r_[0.,[100-v["metrics"]["vmaf"] for v in scores]]


def cues(rgb):
    start = perf_counter()
    loss = adjacent(rgb)
    mid = perf_counter()
    y = rgb.astype(np.float32).mean(3)
    diff = np.diff(y,axis=0,prepend=y[:1])
    motion = abs(np.diff(rgb.astype(np.int16),axis=0,prepend=rgb[:1])).mean((1,2,3))
    raw = np.column_stack((motion,diff.mean((1,2)),diff.std((1,2)),
                           (diff>10).mean((1,2)),(diff< -10).mean((1,2)),loss))
    return raw,[mid-start,perf_counter()-mid]


def features(raw,fused):
    x = raw if fused else raw[:,:-1]
    x = np.clip((x-np.median(x,0))/np.maximum(x.std(0),1e-8),-5,5)
    return np.lib.stride_tricks.sliding_window_view(np.pad(x,((2,2),(0,0)),mode="edge"),
                                                    5,axis=0).reshape(len(x),-1)


def fit(raw,d,seed,fused):
    x = features(raw,fused)
    net = TinyNet(2,1,12,seed,dim=x.shape[1])
    rng = np.random.default_rng(seed)
    for _ in range(350):
        i = np.concatenate([rng.choice(np.flatnonzero(d==0),16),
                            rng.choice(np.flatnonzero(d!=0),16)])
        _,_,grad = net.loss_grad(x[i],(d[i]==0).astype(int),np.zeros((len(i),1)))
        net.adam_step(grad,.005)
    return net


def infer(net,raw,fused):
    z = net.forward(features(raw,fused))[1]
    return z[:,1]-z[:,0]


def choose(signal):
    if signal is None or len(signal)<12 or not np.isfinite(signal).all():
        raise ValueError("signal required")
    groups = np.array_split(np.arange(4,len(signal)-4),4)
    density = np.lib.stride_tricks.sliding_window_view(np.pad(signal,4,mode="edge"),9).max(1)
    return [[int(q[signal[q].argmax()]) for q in groups],
            [int(q[density[q].argmin()]) for q in groups]]


def grade(p,d):
    return [int((d[p[0]]<=1).sum()),int((d[p[1]]>4).sum()),
            int((d[p[1]]<=1).sum()),int((d[p[0]]>4).sum())]


def run(root):
    folder = root/STUDIES[0]
    frames,digest = read_pixels(folder)
    if digest!=CAL:
        raise ValueError("unapproved calibration")
    raw,t = cues(frames)
    d = commands(folder,len(raw))
    start = perf_counter()
    models = {name+str(seed):(fit(raw,d,seed,fused),fused) for name,fused in
              (("net",False),("fusion",True)) for seed in (3,17,41)}
    result = dict(training=perf_counter()-start,calibration=digest,calibration_time=t,
                  weights={k:{n:v.tolist() for n,v in m.p.items()} for k,(m,_) in models.items()},
                  scenes=[],total={})
    for key in STUDIES[1:]:
        folder = root/key
        frames,digest = read_pixels(folder)
        raw,t = cues(frames)
        start = perf_counter()
        mid = [int(q[len(q)//2]) for q in np.array_split(np.arange(4,len(raw)-4),4)]
        picks = dict(center=[mid,mid],motion=choose(raw[:,0]),vmaf=choose(raw[:,-1]))
        for name,(net,fused) in models.items():
            signal = infer(net,raw,fused)
            picks[name] = choose(signal)
            if fused:
                picks["shift"+name] = choose(np.roll(signal,7))
        elapsed = perf_counter()-start
        # Labels opened after every method has committed to its selections.
        dist = commands(folder,len(raw))
        scores = {k:grade(v,dist) for k,v in picks.items()}
        for k,v in scores.items():
            result["total"][k] = (np.array(result["total"].get(k,[0]*4))+v).tolist()
        result["scenes"].append(dict(source=key,sha=digest,frames=len(raw),times=t,decision=elapsed,
                                     picks=picks,scores=scores))
    return result


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False))
