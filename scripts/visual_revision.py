"""Directional visual review, no audio or hidden rater keys."""
import json
import sys
from scripts.visual_cues import verify_text
from scripts.visual_cues import (np,Path,re,STUDIES,read_pixels,cues,commands,features,TinyNet)


def peaks(score,n=6):
    s = score.copy()
    picks = []
    for _ in range(n):
        i = int(s.argmax())
        picks.append(i)
        s[max(0,i-3):i+4] = -np.inf
    return picks


def hits(picks,labels):
    remaining = set(labels)
    for p in picks:
        matched = [i for i in remaining if abs(i-p)<=1]
        if matched:
            remaining.remove(min(matched,key=lambda i:abs(i-p)))
    return len(labels)-len(remaining)


def compare(a,b,models):
    x,_ = cues(a)
    y,_ = cues(b)
    # Scale each stream independently, no score or timeline as input.
    out = dict(motion=y[:,0],delta=y[:,0]-x[:,0],vmaf=y[:,-1]-x[:,-1],
               pixels=abs(b.astype(np.int16)-a).mean((1,2,3)))
    for name,p in models.items():
        weights = {k:np.asarray(v) for k,v in p.items()}
        net = TinyNet(2,1,12,dim=weights["W1"].shape[1])
        net.p = weights
        fused = name.startswith("fusion")
        h1,v1 = net.forward(features(x,fused))
        h2,v2 = net.forward(features(y,fused))
        out[name] = (v2[:,1]-v2[:,0])-(v1[:,1]-v1[:,0])
        out["hidden"+name] = np.linalg.norm(h2-h1,axis=1)
    return {k:peaks(v) for k,v in out.items()}


def run(root,models):
    scenes = []
    for k in STUDIES[3:]:
        src = root/k
        dst = root/k.replace("before","after")
        a,ha = read_pixels(src)
        b,hb = read_pixels(dst)
        fwd = compare(a,b,models)
        rev = compare(b,a,models)
        # Unseal only edit labels for scoring after both directional choices.
        old = np.flatnonzero(commands(src,len(a))==0)
        verify_text(dst,"edit")
        txt = (dst/"edit.act").read_text(encoding="utf8")
        tokens = re.findall(r'^gesture.values = "([^"]+)"',txt,re.M)
        assert len(tokens)==1 and len(tokens[0].split())==len(b)
        new = np.flatnonzero(np.asarray(tokens[0].split())!="-")
        assert len(new)==len(old)
        moved = new!=old
        add = new[moved]
        removed = old[moved]
        scores = {name:[hits(fwd[name],add),hits(rev[name],removed),
                        hits(rev[name],add),hits(fwd[name],removed)] for name in fwd}
        scenes.append(dict(scene=k,hashes=[ha,hb],forward=fwd,reverse=rev,
                           moved=len(add),scores=scores))
    return dict(scenes=scenes,total={k:np.sum([s["scores"][k] for s in scenes],0).tolist()
                                    for k in scenes[0]["scores"]})


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())["weights"])))
