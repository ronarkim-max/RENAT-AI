"""Non-reproducing audiovisual evidence. Only aggregate decisions leave the process."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scripts.binding_clap import folders,sound
from scripts.visual_cues import read_pixels
from scripts.visual_correspondence import motion


def corr(a,b):
    a,b = a-a.mean(),b-b.mean()
    return float(a@b/max(1e-14,np.linalg.norm(a)*np.linalg.norm(b)))


def space(rgb):
    # Vectorized equivalent of e7f9f49 scripts/artwork_space.py:negative_space
    lit = rgb.sum(axis=3)>3*255*.035
    inside = np.maximum.accumulate(lit,2)&np.maximum.accumulate(lit[:,:,::-1],2)[:,:,::-1]
    return (inside&~lit).mean((1,2))


def rms(x):
    return np.sqrt((x.reshape(-1,2000,2).astype(float)**2).mean((1,2)))


def align(rgb,x):
    pulse = np.maximum(0,np.diff(rms(x),prepend=0))
    change = motion(rgb)
    lags = np.arange(-9,10)
    return int(lags[np.argmax([corr(pulse[9:-9],change[9+k:len(change)-9+k]) for k in lags])])


def residual(ref,x):
    gain = float(np.sum(x*ref,dtype=float)/np.sum(ref*ref,dtype=float))
    if gain<=1e-6:
        raise ValueError("invalid reference gain")
    return x/gain-ref


def evidence(gap,ref,x):
    d = rms(x-ref)
    src = rms(ref)[:-6]
    response = d[6:]/np.maximum(src,1e-6)
    corrected = rms(residual(ref,x))[6:]/np.maximum(src,1e-6)
    return dict(raw=corr(gap[:-7],response[1:]),corrected=corr(gap[:-7],corrected[1:]),
                reversed=corr(gap[::-1][:-7],response[1:]),
                displaced=corr(np.roll(gap,37)[:-7],response[1:]),
                energy=float(np.mean(x**2)),difference=float(np.linalg.norm(d)))


def contrast(panel,a,b):
    def vector(k):
        s = np.array(panel[k]["sim"])
        return s[:,::2]-s[:,1::2]
    return (vector(a)-vector(b)).tolist()


def run(root,teacher):
    results = {}
    for i in (0,3):
        start = perf_counter()
        p = folders(root,i)
        images = {k:read_pixels(v) for k,v in p.items()}
        audio = {k:sound(v) for k,v in p.items()}
        if len({images[k][1] for k in ("cut","D","projected","shuffled")})!=1:
            raise ValueError("not a matched visual control")
        if not all(np.array_equal(audio[k],audio["cut"]) for k in ("B","C")):
            raise ValueError("not a matched sound control")
        if images["C"][1]==images["cut"][1] or np.array_equal(audio["D"],audio["cut"]):
            raise ValueError("missing intervention")
        loaded = perf_counter()-start
        start = perf_counter()
        gap = space(images["cut"][0])
        ref = audio["cut"]
        panel = teacher["panels"][str(i)]
        stats = {k:evidence(gap,ref,audio[k]) for k in ("D","projected","shuffled")}
        gain = {k:evidence(gap,ref,.5*audio[k]) for k in ("projected","shuffled")}
        lags = {k:align(images[k][0],audio[k]) for k in ("B","C")}
        results[str(i)] = dict(load=loaded,seconds=perf_counter()-start,stats=stats,
            gain=gain,lags=lags,echo=contrast(panel,"D","cut"),
            order=contrast(panel,"projected","shuffled"),same_pixels=True,same_audio=True)
    return results


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())),allow_nan=False))
