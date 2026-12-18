"""Reject downsampling when actual inputs vary within blocks. Development only."""
import json
from time import perf_counter
from scripts.output_check import np,inputs,costs,corpus


def choose_stride(u):
    return 1 if np.max(np.ptp(u.reshape(len(u),-1,4),axis=2))>.08 else 4


def run():
    laws = corpus(10501,64)
    results = {}
    for mode in ("smooth","stress","jump"):
        u,goal = inputs(mode=="stress")
        if mode=="jump":
            u[:,181] = -u[:,181]
        s = choose_stride(u)
        records = []
        for law in laws:
            t = perf_counter()
            full = costs(law,u,goal,1)
            exact = perf_counter()-t
            t = perf_counter()
            coarse = costs(law,u,goal,4)
            cost = perf_counter()-t
            if full is None:
                raise ArithmeticError
            chosen = full if s==1 or coarse is None else coarse
            records.append(dict(exact=exact,coarse=cost,span=np.ptp(full,axis=0).tolist(),
                 overflow=coarse is None,
                 loss=(full[chosen.argmin(0),np.arange(2)]-full.min(0)).tolist(),
                 ungated=(full[(full if coarse is None else coarse).argmin(0),np.arange(2)]-full.min(0)).tolist()))
        results[mode] = dict(stride=s,records=records)
    return results


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
