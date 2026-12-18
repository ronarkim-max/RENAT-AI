"""Local media needed. No hidden keys, blind ratings, or audio read."""
from pathlib import Path
import json
import sys
from itertools import combinations
from scripts import visual_cues as c,visual_path as p,visual_revision as r,visual_correspondence as v


def strip(obj):
    if isinstance(obj,dict):
        return {k:strip(value) for k,value in obj.items() if k not in
                ("times","training","decision","calibration_time")}
    return [strip(a) for a in obj] if isinstance(obj,list) else obj


def check(root,artifacts):
    def verify(key,obj):
        assert strip(obj)==strip(json.loads((artifacts/(key+".json")).read_bytes())),key
        print(key,"matches")
        return obj
    initial = verify("visual",c.run(root))
    path = verify("path",p.run(root,initial))
    verify("directional",r.run(root,path["weights"]))
    verify("correspondence",v.run(root))
    for i,j in combinations(c.STUDIES[3:],2):
        a,b = [c.read_pixels(root/k)[0] for k in (i,j)]
        print(i,j,"unfiltered",len(v.match(v.motion(a),v.motion(b))))
        assert v.review(a,b)==("check identity",[])
    for i in ("0","3"):
        a,b = [c.read_pixels(root/"space01"/(i+"-"+k))[0] for k in ("changed","projected")]
        assert not v.review(a,b)[1]


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
