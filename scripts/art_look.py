"""Make bounded observation requests and numerical edits for a disposable score."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import art_order, art_perception as eyes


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


def witnesses(original, coarse, req, directory):
    def check(ok, message):
        if not ok:
            raise ValueError(message)
    w = read(directory/"odd.json")
    times = np.asarray(req["times"])
    check(times.shape==(64,) and np.isfinite(times).all() and times.min()>=0 and times.max()<24
          and np.all(np.diff(times)>0) and np.array_equal(times*16 % 16, np.arange(64)%16),
          "invalid schedule")
    check(w["stamp"] == original["stamp"] and w["camera"] == original["frames"]["camera"]
          and w["times"] == req["times"][1::2] and w["frames"]==32
          and req["hash"]==w["stamp"]["hash"] and req["revision"]==w["stamp"]["revision"],
          "witness not tied to the original request")
    odd = load(directory/"odd.rgba",w["hash"],np.uint8,(32,100,160,4))
    x = np.empty((64,100,160,4),np.uint8)
    x[::2] = coarse[(times[::2]*8).astype(int)]
    x[1::2] = odd
    return x


def run(src,dest,detail=None,witness=None):
    start = perf_counter()
    meta,audio,frames,d,req = observe(src)
    if detail is None:
        dest.mkdir(exist_ok=False)
        write(dest/"request.json",req)
        print(req["selected"],d["timing"])
        return
    if witness is None:
        raise ValueError("a separate interstitial witness is required for detailed observations")
    fine = read(detail/"detail.json")
    if (req!=read(dest/"request.json") or req["times"]!=fine["times"]
            or fine["camera"]!={**meta["frames"]["camera"],"width":384,"height":240}
            or fine["frames"]!=64 or fine["blank"]
            or meta["stamp"]!=fine["stamp"]):
        raise ValueError("detail not tied to request")
    zoom = load(detail/"detail.rgba",fine["hash"],np.uint8,(64,240,384,4))
    reference = witnesses(meta,frames,req,witness)
    checked = eyes.confirm(d,frames,zoom)
    notes = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in d.items()}
    try:
        binding = art_order.verify(reference,zoom)
        plans = eyes.alternatives(d,checked,audio,meta["quality"])
        opposition = eyes.voice(d,checked,intent="fracture").tolist()
    except eyes.InsufficientEvidence as e:
        write(dest/"defer.json",dict(reason=str(e),notes=notes,checked=checked))
        raise
    for p in plans:
        p.update(base=meta["token"],lead=meta["digests"]["lead"],original=meta["digests"])
        write(dest/(p["arm"]+".json"),p)
    record = dict(observations=notes,temporal_binding=binding,detail=checked,opposition=opposition,
                  comparisons=plans,processing_s=round(perf_counter()-start,5))
    write(dest/"critique.json",record)
    print(checked,plans[1]["levels"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--detail",type=Path)
    p.add_argument("--witness",type=Path)
    run(**vars(p.parse_args()))
