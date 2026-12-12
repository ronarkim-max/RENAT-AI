"""Zero-shot transfer to Table CPU mesh pixels and native 48 kHz mixes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis.util import sha256_bytes
from scripts import av_fusion_eval as test, av_table_mixtures as table


def inputs(root, record):
    directory = root/str(record["seed"])
    data = table.read(directory)
    if ([sha256_bytes(x.tobytes()) for x in data] != record["sha256"]
            or sha256_bytes((directory/"score.act").read_bytes()) != record["act"]):
        raise ValueError("changed render")
    return data


def records(root):
    raw = (root/"manifest.jsonl").read_bytes()
    entries = [json.loads(line) for line in raw.splitlines()]
    seeds = {r["seed"] for r in entries}
    if (not seeds or min(seeds) < table.START or len(seeds) != len(entries)
            or {r["kind"] for r in entries} != set(table.KINDS)):
        raise ValueError("expected all development conditions and distinct seeds")
    return entries


def run(weights, directory, out):
    models, _ = test.load(weights)
    entries = records(directory)
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(models={key: [model.visual.param_hash()] +
                          ([model.gate.param_hash()] if hasattr(model, "gate") else [])
                          for key, model in models.items()}, cases={})
    with (out/"table-observations.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for kind in table.KINDS:
            rows = []
            start = perf_counter()
            for e in entries:
                if e["kind"] != kind:
                    continue
                panels, mix, target = inputs(directory, e)
                r = test.measure(e["seed"], panels, mix, target, models, sr=table.SR, fps=table.FPS, extra=True)
                if not rows:
                    # Independent call with just pixels and mixed samples must
                    # agree with the faster shared-feature comparison harness.
                    for name, model in models.items():
                        y = model.separate(panels, mix, sr=table.SR, fps=table.FPS)
                        np.testing.assert_allclose(test.dev.scores(y, target),
                                                   r["metrics"][name], atol=1e-6, rtol=0.)
                f.write(json.dumps(dict(render=e, **r), separators=(",", ":"), allow_nan=False)+"\n")
                rows.append(r)
            f.flush()
            summary["cases"][kind] = result = test.summarize(rows)
            result["eval_s"] = round(perf_counter()-start, 4)
            print(kind, len(rows), {k: v["improvement"]["mean"] for k, v in result["methods"].items()},
                  flush=True)
    (out/"table-results.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                           encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
