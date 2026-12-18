"""Replay the first exploratory panel and repeat warm timing on a fixed batch."""
import json
import sys
from scripts.contact_open import compare,panel
from scripts.contact_design import A,np,TinyNet,draw,force,SIGMA,CUT


def replay(wide):
    result = {}
    for i,k in enumerate(("base","power","rotated","variable")):
        theta,y = draw(3700+i,512,k)
        if k=="variable":
            rng = np.random.default_rng(3800)
            theta[:,0] = rng.uniform(0,2,len(theta))
            y = np.searchsorted(CUT,force(theta,A,"base")[:,None,:]+rng.normal(0,SIGMA,(512,4,1)))
        result[k] = {name:compare((theta,y),k,b,a)
                     for name,b,a in (("fixed",False,False),("narrow",False,True),
                                      ("wide_fixed",True,False),("wide",True,True))}
    data = panel(4103,512,"variable")
    student = TinyNet(16,1,32,3,dim=8)
    student.p = {k:np.array(v) for k,v in wide["3"]["weights"].items()}
    times = {"teacher":[],"student":[]}
    for i in range(16):
        for name in (list(times) if i%2 else list(times)[::-1]):
            row = compare(data,"variable",True,True,None if name=="teacher" else student)
            if i:
                times[name].append([row["policy_seconds"],row["seconds"],row["setup"]])
    result["times"] = times
    return result


if __name__=="__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(replay(json.load(f)),allow_nan=False))
