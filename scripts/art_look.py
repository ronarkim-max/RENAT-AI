"""Make bounded observation requests and numerical edits for a disposable score."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import art_perception as eyes


def read(p):
    return json.loads(p.read_bytes())


def write(p,x):
    with p.open("x",encoding="utf8",newline="\n") as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.write("\n")


def load(p,expected,dtype,shape):
    data = p.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("sensory evidence does not match")
    return np.frombuffer(data,dtype=dtype).reshape(shape)


def observe(src):
    meta = read(src/"take.json")
    s = meta["stamp"]
    if meta["arm"]!="A" or s["hash"]!=meta["token"]["hash"] or s["revision"]!=meta["token"]["revision"]:
        raise ValueError("expected original revision")
    audio = load(src/"audio.f32le",meta["pcm"],"<f4",(s["samples"],2))
    frames = load(src/"coarse.rgba",meta["frames"]["hash"],np.uint8,(192,100,160,4))
    d = eyes.describe(audio,frames,rate=s["audioRate"],fps=meta["fps"])
    req = dict(hash=s["hash"],revision=s["revision"],**eyes.request(d))
    return meta,audio,frames,d,req


def run(src,dest,detail=None):
    start = perf_counter()
    meta,audio,frames,d,req = observe(src)
    if detail is None:
        dest.mkdir(exist_ok=False)
        write(dest/"request.json",req)
        print(req["selected"],d["timing"])
        return
    fine = read(detail/"detail.json")
    if (req!=read(dest/"request.json") or req["times"]!=fine["times"]
            or fine["camera"]!={**meta["frames"]["camera"],"width":384,"height":240}
            or fine["frames"]!=64 or fine["blank"]
            or meta["stamp"]!=fine["stamp"]):
        raise ValueError("detail not tied to request")
    zoom = load(detail/"detail.rgba",fine["hash"],np.uint8,(64,240,384,4))
    checked = eyes.confirm(d,frames,zoom)
    notes = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in d.items()}
    try:
        plans = eyes.alternatives(d,checked,audio,meta["quality"])
        opposition = eyes.voice(d,checked,intent="fracture").tolist()
    except eyes.InsufficientEvidence as e:
        write(dest/"defer.json",dict(reason=str(e),notes=notes,checked=checked))
        raise
    for p in plans:
        p.update(base=meta["token"],lead=meta["digests"]["lead"],original=meta["digests"])
        write(dest/(p["arm"]+".json"),p)
    record = dict(observations=notes,detail=checked,opposition=opposition,
                  comparisons=plans,processing_s=round(perf_counter()-start,5))
    write(dest/"critique.json",record)
    print(checked,plans[1]["levels"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--detail",type=Path)
    run(**vars(p.parse_args()))
