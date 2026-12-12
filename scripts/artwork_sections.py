"""Post-pilot counterexamples to applying a single lag across a work."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from genesis import artwork as art
from genesis.experience import ExperienceRegistry
from scripts.artwork_pilot import write

CASES = {"exploratory": ((.25, .5, .75), (-6, -4, 3, 5)),
         "new_combinations": ((.20, .375, .625, .8), (-5, -3, 2, 4))}


def summarize(records):
    return {method: dict(Counter(r[method]["action"] for r in records)) for method in ("whole", "sections")}


def run(root):
    reg = ExperienceRegistry(root/"experience.jsonl")
    net, receipt = art.train(reg, 17)
    result = {"model": receipt["sha256"], "changes": {}, "stationary": [], "shuffles": []}
    for name, (cuts, shifts) in CASES.items():
        rows = []
        for idx, target in ((0, 0), (3, 3)):
            reference, media = art.read_study(root/(str(idx)+"-C"))
            for fraction in cuts:
                cut = int(len(reference.audio)*fraction)
                for shift in shifts:
                    before = art.shifted(reference, shift)
                    picture = np.concatenate((before.visual[:cut], reference.visual[cut:]))
                    trace = art.Trace(reference.audio, picture)
                    whole, local = art.infer(trace, net, sections=False), art.infer(trace, net)
                    rows.append(dict(id=idx, source=media["head"]["hash"], frames=len(picture),
                                     cut=cut, shift=shift, whole=art.critique(whole, target),
                                     sections=art.critique(local, target), lags=local.get("windows", [])))
        result["changes"][name] = dict(summary=summarize(rows), observations=rows)
    for idx, target in enumerate([0, 0, 3, 3]):
        trace, _ = art.read_study(root/(str(idx)+"-A"))
        obs = art.infer(trace, net)
        result["stationary"].append(dict(id=idx, target=target, observation=obs, decision=art.critique(obs, target)))
    for idx in (0, 3):
        ref, _ = art.read_study(root/(str(idx)+"-C"))
        rng = np.random.default_rng(2207+idx)
        accepted = []
        for i in range(150):
            shuffled = art.Trace(ref.audio, ref.visual[rng.permutation(len(ref.audio))])
            value = art.infer(shuffled, net)
            if value["lag"] is not None:
                accepted.append(dict(trial=i, lag=value["lag"]))
        result["shuffles"].append(dict(id=idx, trials=150, accepted=accepted))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = run(args.study)
    write(args.out, data)
    print({k: r["summary"] for k, r in data["changes"].items()})
    print([r["decision"] for r in data["stationary"]])
    print(data["shuffles"])
