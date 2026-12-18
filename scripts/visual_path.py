"""Post-hoc timing repair for the explicit audited visual paths only."""
import json
import re
import sys
from pathlib import Path
import numpy as np
from scripts.visual_cues import (STUDIES,CAL,read_pixels,commands,cues,fit,infer,choose,grade)


def latency(score):
    # Reject ambiguous graphs. No claim of a general Act compiler.
    edges = {s.strip() for s in score.splitlines() if " -> " in s}
    if {"pulseSize -> lag.in","lag -> breathe.a","breathe -> eye.scale"} <= edges:
        match = re.findall(r"^lag = delay\(delay_s=([\d.]+), max_delay_s=1, mix=1, feedback=0\)$",score,re.M)
        if len(match)==1 and "frame=24" in score:
            return round(float(match[0])*24)
    if "gestureSize -> eye.s1" in edges or {"gestureSize -> compress.a","compress -> eye.scale"} <= edges:
        return 0
    raise ValueError("unverified path")


def delayed(folder,n):
    lag = latency((folder/"score.act").read_text(encoding="utf8"))
    events = np.flatnonzero(commands(folder,n)==0)+lag
    events = events[events<n]
    return lag,np.min(abs(np.arange(n)[:,None]-events),axis=1)


def high(folder,n):
    # Read one frame at a time, no audio, no conversion or file export.
    data = []
    prev = None
    import hashlib
    digest = hashlib.sha256()
    with (folder/"screen.rgb").open("rb") as src:
        for _ in range(n):
            frame = src.read(768*768*3)
            if len(frame)!=768*768*3:
                raise ValueError("incomplete frame")
            digest.update(frame)
            x = np.frombuffer(frame,dtype=np.uint8).astype(np.int16)
            data.append(float(abs(x-prev).mean()) if prev is not None else 0.)
            prev = x
        if src.read(1):
            raise ValueError("unexpected frame")
    if digest.hexdigest()!=json.loads((folder/"observation.json").read_bytes())["media"]["rgb"]:
        raise ValueError("unbound preview")
    return np.array(data)


def run(root,record):
    cal = root/STUDIES[0]
    video,digest = read_pixels(cal)
    if digest!=CAL:
        raise ValueError("wrong calibration")
    source,_ = cues(video)
    _,labels = delayed(cal,len(source))
    models = {name+str(seed):(fit(source,labels,seed,fused),fused) for name,fused in
              (("net",False),("fusion",True)) for seed in (3,17,41)}
    out = dict(scenes=[],total={},weights={k:{n:v.tolist() for n,v in m.p.items()}
                                           for k,(m,_) in models.items()})
    for before,key in zip(record["scenes"],STUDIES[1:],strict=True):
        folder = root/key
        frames,digest = read_pixels(folder)
        if digest!=before["sha"]:
            raise ValueError("source mismatch")
        raw,_ = cues(frames)
        picks = {k:v for k,v in before["picks"].items() if k in ("center","motion","vmaf")}
        signals = {name:infer(m,raw,f) for name,(m,f) in models.items()}
        for name,s in signals.items():
            picks[name] = choose(s)
        plain = np.median([v for k,v in signals.items() if k.startswith("net")],axis=0)
        picks["median"] = choose(plain)
        picks["shift"] = choose(np.roll(plain,7))
        # Commit frame choices before inspecting scene-specific timing metadata.
        lag,dist = delayed(folder,len(raw))
        scores = {k:grade(p,dist) for k,p in picks.items()}
        for k,v in scores.items():
            out["total"][k] = (np.array(out["total"].get(k,[0]*4))+v).tolist()
        prev = {k:grade(p,dist) for k,p in before["picks"].items()}
        audit = dict(scene=key,delay=lag,picks=picks,scores=scores,old_regraded=prev)
        if key.startswith("pilot01/"):
            h = high(root/"edition"/folder.name,len(raw))
            audit["hires"] = dict(correlation=float(np.corrcoef(raw[:,0],h)[0,1]),
                                 peaks=choose(h),score=grade(choose(h),dist))
        out["scenes"].append(audit)
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())),allow_nan=False))
