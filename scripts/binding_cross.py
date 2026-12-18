"""Crossed reference test, output scalar decisions only. No audio synthesis."""
import json
import sys
from pathlib import Path
from scripts.binding_audit import np,corr,space,sound,read_pixels,rms
from scripts.visual_correspondence import motion


def coefficients(x,ref,delay=6):
    # Within each frame remove the component predictable from the direct input.
    def frames(v):
        return v.reshape(-1,4000).astype(float)
    y,r = frames(x)[delay:],frames(ref)
    direct,late = r[delay:],r[:-delay]
    def dot(a,b):
        return np.einsum("ij,ij->i",a,b)
    orth = late-direct*(dot(direct,late)/np.maximum(dot(direct,direct),1e-12))[:,None]
    denom = dot(orth,orth)
    weight = denom>max(1e-9,np.median(denom)*.01)
    return dot(y,orth)/np.maximum(denom,1e-12),weight


def matrix(vis,audio,ref,d=6):
    rows = []
    for x in audio:
        g,keep = coefficients(x,ref,d)
        # One frame of history, then d frames of reference delay.
        rows.append([corr(v[:-d-1][keep[1:]],g[1:][keep[1:]]) for v in vis])
    return np.array(rows).T


def summarize(m):
    return dict(scores=m.tolist(),margin=float(m[0,0]+m[1,1]-m[0,1]-m[1,0]),
                rows=[bool(m[i,i]>m[i,1-i]) for i in range(2)])


def run(root):
    out = {}
    for i in (0,3):
        folders = {k:root/"space01"/(str(i)+"-"+k)
                   for k in ("projected","fixed","changed","reobserved","shuffled")}
        original,ha = read_pixels(folders["projected"])
        changed,hb = read_pixels(folders["changed"])
        if ha==hb or any(read_pixels(folders[k])[1]!=hb for k in ("fixed","reobserved")):
            raise ValueError("unmatched visual intervention")
        ref = sound(folders["changed"])
        audio = [sound(folders[k]) for k in ("fixed","reobserved")]
        if not np.array_equal(audio[0],sound(folders["projected"])):
            raise ValueError("unmatched source")
        gaps = list(map(space,(original,changed)))
        mot = list(map(motion,(original,changed)))
        alt = sound(folders["shuffled"])
        pair = matrix(gaps,audio,ref)
        scaled = matrix(gaps,[.5*audio[0],.8*audio[1]],ref)
        blind = matrix(gaps,[audio[0],alt],ref)[0]
        out[str(i)] = dict(gaps=summarize(pair),gain=summarize(scaled),
            wrong_delay=summarize(matrix(gaps,audio,ref,3)),
            motion=summarize(matrix(mot,audio,ref)),
            backwards=summarize(matrix([v[::-1] for v in gaps],audio,ref)),
            ordered_vs_shuffled=blind.tolist(),
            gain_error=float(abs(pair-scaled).max()))
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False))
