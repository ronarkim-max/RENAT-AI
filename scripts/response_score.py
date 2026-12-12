"""Score already-committed predictions against independently rendered coordinates.

This module has no update path for the models. The control responses used for
scoring are never read by response_train or response_replay.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from genesis.util import sha256_bytes, sha256_obj
from scripts import response_replay as protocol

PREDICTIONS = (Path(__file__).resolve().parents[1]/"research/genesis/pc-av-2026-12-12"
               /"response-predictions.sha256.json")


def units(family):
    return np.array([1.,1.,5.] if family == "form" else [6.,.25,np.log(2.)])


def error(predicted, observed, family):
    y = np.asarray(predicted)
    if y.shape != observed.shape or not np.isfinite(y).all() or not np.isfinite(observed).all():
        raise ValueError("invalid measurements")
    return np.abs(y-observed)/units(family)


def verified(name, root, answers, requested_hash):
    payload = (answers/(name+".json")).read_bytes()
    if sha256_bytes(payload) != requested_hash:
        raise ValueError("wrong prediction bytes")
    record = json.loads(payload)
    src = json.loads((root/name/"pool.json").read_bytes())
    test = json.loads((root/name/"check.json").read_bytes())
    if (not record["graph"] == test["graph"] == src["base"]["graph"]
            or not record["name"] == test["name"] == src["name"] == name
            or src["token"] != test["revision"]
            or not np.array_equal([r["uv"] for r in test["data"]],protocol.CHECK)
            or not np.array_equal([r["uv"] for r in src["data"]],protocol.POOL)):
        raise ValueError("trial mismatch")
    return record,src,test


def case(record, src, test):
    family = src["spec"]["family"]
    observed = np.array([r["measured"] for r in test["data"]])
    pool = np.asarray([r["measured"] for r in src["data"]])
    result = {}
    for policy in ("fixed","active","random"):
        traces = [v for k,v in record["trajectories"].items() if k.split("-")[0] == policy]
        if len(traces) != (12 if policy == "random" else 1):
            raise ValueError("missing policy")
        by_size = {}
        for step,n in enumerate((4,8,12)):
            rows = {}
            for trace in traces:
                r = trace[step]
                ids = r["ids"]
                if (len(set(ids)) != n or len(ids) != n or min(ids)<0 or max(ids)>=36
                        or not np.array_equal(r["seen"],pool[ids])):
                    raise ValueError("incorrect support")
                for name,y in r["predictions"].items():
                    rows.setdefault(name,[]).append(error(y,observed,family))
            for group in ("initial","trained"):
                rows[group] = [a for k,v in rows.items() if k.startswith(group+"-") for a in v]
            by_size[str(n)] = {k: np.mean(v,axis=(0,1)).tolist() for k,v in rows.items()}
        result[policy] = by_size
    return dict(family=family, errors=result,
                active=record["trajectories"]["active"][-1]["ids"],
                graph=record["graph"], script=src["base"]["script"], token=src["token"],
                weights=record["weights"], spec=src["spec"], journal=test["journal"],
                timings=dict(pool_ms=src["ms"],test_ms=test["ms"],rss_kib=test["maxRSSKiB"]),
                span=(np.ptp(observed,axis=0)/units(family)).tolist(),
                predictions_without_profile=sha256_obj(record["trajectories"]),
                pool=pool.tolist(),check=observed.tolist())


def aggregate(works):
    result = {}
    families = sorted({w["family"] for w in works.values()})
    for policy in ("fixed","active","random"):
        result[policy] = {}
        for size in ("4","8","12"):
            stats = {}
            for method in next(iter(works.values()))["errors"][policy][size]:
                fam = {f: float(np.mean([w["errors"][policy][size][method]
                                         for w in works.values() if w["family"] == f]))
                       for f in families}
                stats[method] = dict(mean=float(np.mean(list(fam.values()))), families=fam)
            result[policy][size] = stats
    return result


def run(root,answers,out,digests=PREDICTIONS):
    hashes = json.loads(digests.read_bytes())
    works = {}
    for name in protocol.NAMES:
        record,src,test = verified(name,root,answers,hashes[name])
        if name == protocol.NAMES[0]:
            profile = record["profile"]
        works[name] = case(record,src,test)
    all_scores = aggregate(works)
    output = dict(works=works,aggregate=all_scores,profile=profile)
    with out.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(output,indent=2,allow_nan=False)+"\n")
    for p,sizes in all_scores.items():
        for size,methods in sizes.items():
            print(p,size,{k:round(v["mean"],4) for k,v in methods.items() if "-" not in k})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root","answers","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--digests",type=Path,default=PREDICTIONS)
    run(**vars(p.parse_args()))
