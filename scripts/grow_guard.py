"""Cross-check existing v2 envelope. Never assume it for black-box laws."""
import json
import sys
from scripts.grow_rollout import (np,random_law,random,targets,DT,step,rollout,
                                  predictor,perf_counter,S)


def metadata(laws):
    bounds,damp = [],[]
    for law in laws:
        for i,e in enumerate(law["f"]):
            assert e[0]=="sub" and e[1][0]=="mul" and e[1][2][0]=="tanh"
            assert e[2][0]=="mul" and e[2][2]==("var",i)
            a = e[1][1][1]*law["scale"]
            c = e[2][1][1]*law["scale"]
            assert 0<c*DT<=1 and a>0
            bounds.append(a)
            damp.append(c)
    return np.array(bounds).reshape(-1,2),np.array(damp).reshape(-1,2)


def guarded(f,a,c):
    return lambda x: np.clip(f(x),-a,a)-c*x[:,:2]


def run(graphs,priors,long=False):
    from scripts.reuse_prior import compile_prior
    offset = 100 if long else 0
    rng = random.Random(8900+offset)
    laws = []
    while len(laws)<64:
        law = random_law(rng)
        if law["n"]==2:
            laws.append(law)
    a,c = metadata(laws)
    u = np.repeat(np.random.default_rng(8901+offset).uniform(-1,1,60 if long else 20),10)
    start = perf_counter()
    truth,bad = rollout(lambda x:step(laws,x),u,len(laws))
    exact = perf_counter()-start
    assert not bad.any()
    result = dict(laws=laws,reference_seconds=exact,ood=(np.max(abs(truth),axis=(0,2))>1).tolist(),runs=[])
    for row,exp in zip(graphs["runs"],priors):
        assert row["seed"]==exp["seed"]
        graph = [(p,np.array(w)) for p,w in row["graphs"]["chain"]]
        support = np.random.default_rng(8902+offset+row["seed"]).uniform(-1,1,(S,3))
        y = np.column_stack([targets(law["f"],support)*law["scale"] for law in laws])
        out = {}
        for name in (("linear","raw","prior","mix","poly","flat","random") if long else ("linear","raw","prior","mix","poly")):
            chosen,prior = graph,np.array(exp["prior"])
            if name in ("flat","random"):
                chosen = [(p,np.array(w)) for p,w in row["graphs"][name]]
                train = np.random.default_rng(row["seed"]).uniform(-1,1,(256,3))
                prior = compile_prior(train,targets(sum(graphs["banks"][:2],[]),train),chosen)
            for mode in (("residual",) if long else ("blind","envelope","residual")):
                start = perf_counter()
                target = y
                if mode=="residual":
                    target = y+(support[:,None,:2]*c).reshape(S,-1)
                f = predictor(name,chosen,prior,support,target)
                if mode=="envelope":
                    original = f
                    f = guarded(lambda x:original(x)+c*x[:,:2],a,c)
                elif mode=="residual":
                    f = guarded(f,a,c)
                fit = perf_counter()-start
                start = perf_counter()
                pred,dead = rollout(f,u,len(laws))
                seconds = perf_counter()-start
                if mode!="blind":
                    assert (np.abs(pred)<=np.maximum([.1,.11],a/c)+1e-10).all()
                rmse = np.sqrt(np.mean((truth-pred)**2,axis=(0,2)))
                rmse[dead] = 1e6
                out[name+"_"+mode] = dict(errors=rmse.tolist(),median=float(np.median(rmse)),
                     p90=float(np.quantile(rmse,.9)),failures=int(dead.sum()),fit=fit,seconds=seconds)
        result["runs"].append(out)
    return result


if __name__=="__main__":
    with open(sys.argv[1]) as g,open(sys.argv[2]) as p:
        print(json.dumps(run(json.load(g),json.load(p),"--long" in sys.argv),allow_nan=False))
