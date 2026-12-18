"""Intent-controlled reference selection, with no automatic action on projects."""
import json
from pathlib import Path
import sys
from scripts.binding_transfer import np,measure,corr,TinyNet


def decide(matrix,reference):
    # Columns are anonymous candidate indices. Never default to the current geometry.
    if reference not in ("previous","current"):
        return None
    s = matrix[0 if reference=="previous" else 1]
    if not np.isfinite(s).all() or np.ptp(s)<1e-10:
        return None
    return int(np.argmax(s))


def experiment(case,net=None,anchored=False):
    vis,keep,data = case
    predicted = []
    for exact,m,t in data[:2]:
        if net is None:
            value = exact
        else:
            value = net.forward(m)[1][:,1]
            if anchored:
                # Subtract net response for a direct-only signal with the same
                # observed direct projection. No training on these works.
                null = m.copy()
                null[:,2] = m[:,0]*m[:,1]
                value -= net.forward(null)[1][:,1]
            value = value*t
        predicted.append(value[1:][keep[1:]])
    out = {}
    for shift in (-7,-2,-1,0,1,2,7):
        gap = np.roll(vis,shift,axis=1)
        mat = np.array([[corr(x[:-7][keep[1:]],y) for y in predicted] for x in gap])
        choices = [decide(mat,q) for q in ("previous","current")]
        for row,q in enumerate(("previous","current")):
            assert decide(mat[:,::-1],q)==1-choices[row]
        out[str(shift)] = dict(choice=choices,margin=(mat[:,0]-mat[:,1]).tolist())
    return out


def run(root,bank):
    cases = [measure(root,i) for i in (0,3)]
    result = {"explicit":[experiment(case) for case in cases]}
    for seed in ("3","17","41"):
        net = TinyNet(1,1,16,dim=3)
        net.p = {k:np.array(v) for k,v in bank[seed]["weights"].items()}
        for anchored in (False,True):
            result[seed+("-anchor" if anchored else "")] = [experiment(c,net,anchored) for c in cases]
    return result


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())),allow_nan=False))
