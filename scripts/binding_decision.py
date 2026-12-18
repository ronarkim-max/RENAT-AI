"""Post-hoc review rule. Anonymous pairs, no project writes, no human labels."""
from pathlib import Path
import json
import sys
from scripts.binding_audit import np,contrast


def consistent(diffs):
    a = np.asarray(diffs)
    if not a.size or not np.isfinite(a).all():
        return None
    if (a>0).all():
        return 0
    if (a<0).all():
        return 1
    return None


def decide(diffs,opposite):
    k = consistent(diffs)
    return None if k is None else int(k)^int(opposite)


def run(raw,normalized,choice):
    records = {}
    for j,i in enumerate(("0","3")):
        clips = [contrast(d["panels"][i],"D","cut") for d in (raw,normalized)]
        # First text pair, all windows and levels. Other contrasts are diagnostics.
        echo = np.asarray(clips)[:,:,0]
        records[i] = dict(echo_deltas=echo.tolist(),reflect=decide(echo,False),
                          direct=decide(echo,True))
        for q,k in enumerate(("previous","current")):
            margins = [choice[m][j][str(t)]["margin"][q]
                       for m in ("explicit","3-anchor","17-anchor","41-anchor")
                       for t in (-1,0,1)]
            records[i][k] = dict(choice=consistent(margins),min=min(margins),max=max(margins))
    return records


if __name__=="__main__":
    print(json.dumps(run(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])),allow_nan=False))
