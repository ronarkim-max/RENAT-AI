"""Repeat numeric checks and law-paired uncertainty. Supply report directory."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import grow_transfer,reuse_prior,grow_rollout,grow_guard


def clean(d):
    if isinstance(d,dict):
        return {k:clean(v) for k,v in d.items() if k not in
                ("seconds","train","solve","fit","compile_seconds","reference_seconds")}
    return [clean(v) for v in d] if isinstance(d,list) else d


def main(d):
    def verify(name,value):
        payload = json.loads(json.dumps(value,allow_nan=False))
        expected = json.loads((d/(name+".json")).read_bytes())
        if clean(expected)!=clean(payload):
            raise ValueError(name)
        print(name,"matched")
        return payload
    g = verify("growth",grow_transfer.run())
    p = verify("reuse",reuse_prior.run(g))
    verify("roll",grow_rollout.run(g,p))
    verify("guard",grow_guard.run(g,p))
    r = verify("long",grow_guard.run(g,p,True))
    dif = np.array([np.subtract(t["flat_residual"]["errors"],t["poly_residual"]["errors"])
                    for t in r["runs"]]).mean(0)
    print("flat wins",int(sum(dif<0)), "mean difference",dif.mean(),
          "paired percentile interval", np.quantile(
              np.random.default_rng(19).choice(dif,(4000,len(dif))).mean(1),[.025,.975]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
