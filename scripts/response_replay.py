"""Record predictions before a separate scorer opens unseen Table coordinates."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from genesis import response
from genesis.util import sha256_bytes
from scripts import response_train

SEEDS = (17,47,97)
NAMES = ("act-groove","pulse-piece","tempo-piece","hit-colour","sculpture","visual-arc",
         "sidechain","fm-feedback","fly-by","pluck-piece","falling-drum")
BASELINES = ("nearest","bilinear","quadratic","rbf")
POOL = np.array(list(itertools.product([0,.2,.4,.6,.8,1],repeat=2)))
CHECK = np.array(list(itertools.product([.09,.37,.59,.91],[.14,.31,.64,.83])))
FIRST = (0,5,30,35)
FIXED = ((7,10,25,28),(14,15,20,21))
PAIRS = list(itertools.combinations(range(6),2))
RECTANGLES = np.array([[6*i+j for i in ab for j in cd] for ab in PAIRS for cd in PAIRS])


def models(root):
    trained = {}
    for seed in SEEDS:
        model, actual = response_train.load(root/f"response-{seed}")
        if seed != actual:
            raise ValueError("wrong seed")
        trained[seed] = model
    return trained


def fit_all(x,y,q,trained):
    out = {key:response.baseline(key,x,y,q) for key in BASELINES}
    for seed, model in trained.items():
        out[f"initial-{seed}"] = response.Response(seed).predict(x,y,q)
        out[f"trained-{seed}"] = model.predict(x,y,q)
    out["ensemble"] = np.mean([out["trained-"+str(k)] for k in trained],axis=0)
    return out


def choose(ids, y, trained):
    """Only the observed rows and public control grid are available here."""
    x = POOL[list(ids)]
    guesses = [response.baseline(k,x,y,POOL) for k in ("bilinear","quadratic","rbf")]
    guesses.append(np.mean([m.predict(x,y,POOL) for m in trained.values()],axis=0))
    scale = np.maximum(y.std(0),1e-7)
    disagreement = (np.std(guesses,axis=0)/scale).mean(-1)
    radius = np.sqrt(((POOL[:,None]-x[None])**2).sum(-1).min(1))
    merit = disagreement + .15*radius
    available = RECTANGLES[~np.isin(RECTANGLES,ids).any(1)]
    return tuple(int(i) for i in available[merit[available].sum(1).argmax()])


def trajectory(observe, trained, policy):
    ids = list(FIRST)
    if policy.startswith("random-"):
        rng = np.random.default_rng(int(policy.split("-")[1]))
    for step in range(3):
        x = POOL[ids]
        y = observe(ids)
        if y.shape != (len(ids),3) or not np.isfinite(y).all():
            raise ValueError("missing observation")
        out = fit_all(x,y,CHECK,trained)
        yield dict(ids=ids.copy(), seen=y.tolist(), predictions={k:v.tolist() for k,v in out.items()})
        if step == 2:
            break
        if policy == "fixed":
            extra = FIXED[step]
        elif policy == "active":
            extra = choose(ids,y,trained)
        elif policy.startswith("random-"):
            legal = RECTANGLES[~np.isin(RECTANGLES,ids).any(1)]
            extra = legal[rng.integers(len(legal))]
        else:
            raise ValueError("unknown policy")
        ids.extend(map(int,extra))
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate intervention")


def profile(steps, trained):
    x = POOL[steps[2]["ids"]]
    y = np.asarray(steps[2]["seen"])
    partial = steps[1]
    operations = {name: (lambda key=name:response.baseline(key,x,y,CHECK)) for name in BASELINES}
    operations["trained-17"] = lambda: trained[17].predict(x,y,CHECK)
    operations["committee"] = lambda: choose(partial["ids"],np.asarray(partial["seen"]),trained)
    stats = {}
    for key, fn in operations.items():
        fn()
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        times = []
        for _ in range(100):
            start = perf_counter()
            fn()
            times.append((perf_counter()-start)*1e6)
        stats[key] = dict(traced_peak=peak,p50_p95_us=np.percentile(times,[50,95]).round(3).tolist())
    return stats


def run(weights,root,out):
    out.mkdir(parents=True,exist_ok=False)
    trained = models(weights)
    for name in NAMES:
        block = json.loads((root/name/"pool.json").read_bytes())
        if block["name"] != name or not np.array_equal([row["uv"] for row in block["data"]],POOL):
            raise ValueError("unexpected source or policy grid")

        def reveal(ids):
            return np.array([block["data"][i]["measured"] for i in ids],dtype=float)

        policies = ["fixed","active",*(f"random-{i}" for i in range(12))]
        record = dict(name=name, graph=block["base"]["graph"],
                      weights=[m.basis.param_hash() for m in trained.values()],
                      trajectories={key:list(trajectory(reveal,trained,key)) for key in policies})
        if name == NAMES[0]:
            record["profile"] = profile(record["trajectories"]["active"],trained)
        payload = json.dumps(record,separators=(",",":"),allow_nan=False).encode()
        with (out/(name+".json")).open("xb") as f:
            f.write(payload)
        print(name,sha256_bytes(payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("weights","root","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
