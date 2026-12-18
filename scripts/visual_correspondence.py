"""Directional change correspondence in original RGB time coordinates."""
import json
import sys
from scripts.visual_cues import np,Path,commands,read_pixels,STUDIES,re
from scripts.visual_path import delayed
from scripts.visual_cues import verify_text


def motion(rgb):
    return abs(np.diff(rgb.astype(np.int16),axis=0,prepend=rgb[:1])).mean((1,2,3))


def match(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("aligned finite responses required")
    def events(v):
        pad = np.pad(v,2,constant_values=-np.inf)
        return np.flatnonzero((v>.20*np.max(abs(a-b))) &
                              (np.argmax(np.lib.stride_tricks.sliding_window_view(pad,5),1)==2))
    old,new = events(a-b),events(b-a)
    if not len(old) or not len(new):
        return []
    gaps = new[None,:]-old[:,None]
    # Prefer coherent nonzero displacements. No prescribed direction or count.
    ds,counts = np.unique(gaps[abs(gaps)<=24],return_counts=True)
    if not len(ds) or counts.max()<2:
        return []
    best = ds[counts==counts.max()]
    if len(best)!=1:
        return []
    return [[int(old[i]),int(new[j])] for i,j in zip(*np.where(gaps==best[0]))]


def review(a,b):
    if a.shape!=b.shape:
        raise ValueError("aligned RGB timelines required")
    x,y = a.mean(0).ravel(),b.mean(0).ravel()
    x,y = x-x.mean(),y-y.mean()
    similarity = float((x@y)/max(1e-10,np.linalg.norm(x)*np.linalg.norm(y)))
    if similarity<.95:
        return "check identity",[]
    return "candidate only",match(motion(a),motion(b))


def run(root):
    groups = [(k,k.replace("before","after")) for k in STUDIES[3:]]
    groups += [("pilot01/0-A","pilot01/1-A"),("pilot01/2-A","pilot01/3-A")]
    out = []
    for first,second in groups:
        a,ha = read_pixels(root/first)
        b,hb = read_pixels(root/second)
        x,y = motion(a),motion(b)
        status,picks = review(a,b)
        assert status=="candidate only" and picks==match(x,y)
        assert sorted([q,p] for p,q in picks)==match(y,x)
        assert not match(x,x)
        t = np.flatnonzero(delayed(root/first,len(a))[1]==0)
        if first.startswith("pilot"):
            u = np.flatnonzero(delayed(root/second,len(b))[1]==0)
        else:
            verify_text(root/second,"edit")
            txt = (root/second/"edit.act").read_text(encoding="utf8")
            u = np.flatnonzero(np.array(re.findall(r'^gesture.values = "([^"]+)"',txt,re.M)[0].split())!="-")
        assert len(t)==len(u)
        expected = [(int(i),int(j)) for i,j in zip(t,u) if i!=j]
        hit = sum((p,q) in expected for p,q in picks)
        out.append(dict(pair=[first,second],hashes=[ha,hb],proposals=picks,correct=hit,possible=len(expected)))
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
