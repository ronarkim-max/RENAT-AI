"""Reconstruct frozen predictions and paired statistics from compact evidence."""
import argparse
import json
from pathlib import Path

import numpy as np

from genesis.util import sha256_bytes, sha256_obj
from scripts import response_replay as replay, response_score as score


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(ok, details):
    if not ok:
        raise ValueError(details)


def evidence(folder, weights=None):
    forecasts = json.loads((folder/"response-predictions.sha256.json").read_bytes())
    data = rows(folder/"response-observations.jsonl")
    results = json.loads((folder/"response-results.json").read_bytes())
    works = {row["name"]: row for row in data}
    require(len(data) == len(works) and tuple(works) == replay.NAMES, "work names")
    require(score.aggregate(works) == results["aggregate"], "family aggregation")
    if weights is not None:
        trained = replay.models(weights)
        policies = ["fixed", "active", *(f"random-{i}" for i in range(12))]
        for name, work in works.items():
            pool = np.asarray(work["pool"])
            traces = {k:list(replay.trajectory(lambda ids: pool[ids], trained, k))
                      for k in policies}
            block = dict(name=name, graph=work["graph"],
                         weights=[m.basis.param_hash() for m in trained.values()],
                         trajectories=traces)
            # Timing is not reproducible. Reinsert the recorded first-run profile
            # for the historical file hash only, never for predicting anything.
            if name == replay.NAMES[0]:
                block["profile"] = results["profile"]
            require(sha256_obj(traces) == work["predictions_without_profile"], name+" content")
            raw = json.dumps(block, separators=(",",":"), allow_nan=False).encode()
            require(sha256_bytes(raw) == forecasts[name], name+" predictions")
            src = dict(spec=work["spec"], data=[dict(measured=x) for x in pool],
                       token=work["token"], base=dict(script=work["script"]),
                       ms=work["timings"]["pool_ms"])
            check = dict(data=[dict(measured=x) for x in work["check"]], journal=work["journal"],
                         ms=work["timings"]["test_ms"], maxRSSKiB=work["timings"]["rss_kib"])
            require(score.case(block, src, check)["errors"] == work["errors"], name+" scores")
    edits = rows(folder/"response-edits.jsonl")
    fresh = {(e["arm"],e["index"]): e for e in edits if e["group"] == "fresh"}
    costs = rows(folder/"response-cost.jsonl")
    paired = {(e["arm"],e["index"]): e for e in costs}
    require(len(edits) == 31 and len(fresh) == len(costs) == len(paired) == 24,
            "incomplete or duplicate trial")
    for i in range(5,17):
        a,b = (fresh[arm,i] for arm in ("learned","simple"))
        for key in ("seen","context","before","target"):
            require(a[key] == b[key], (i,key))
        for key in ("rbf","quadratic"):
            # Spread describes the arm-specific committee, not this predictor.
            for field in ("uv", "predicted", "predicted_cost", "actual"):
                require(a["candidates"][key][field] == b["candidates"][key][field],
                        (i,key,field))
    for arm in ("learned","simple"):
        group = [fresh[arm,i] for i in range(5,17)]
        samples = [paired[arm,i] for i in range(5,17)]
        for e,r in zip(group,samples):
            require(e["check"] == r["check"] and e["choice"]["cost"] == r["post"]
                    and r["observations"] == 17+4*int(e["recovery"] is not None),
                    "repeat mismatch")
        print(arm, "first", {k:sum(e["candidates"][k]["actual"]["cost"]<=1 for e in group)
                             for k in group[0]["candidates"]})
        print("cross", sum(e["initial"]["cost"]<=1 for e in group),
              "final", sum(e["check"]["verified_edit"] for e in group),
              "renders", sum(r["observations"] for r in samples))
        for name in ("post","wall_s","sampled_cpu_s","peak_rss_sum"):
            print(name, "p50,p95", np.percentile([s[name] for s in samples],[50,95]))
    print("verified", len(works), "works,", len(edits), "trials,",
          "regenerated forecasts" if weights is not None else "aggregates only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=score.PREDICTIONS.parent)
    parser.add_argument("--weights", type=Path)
    evidence(**vars(parser.parse_args()))
