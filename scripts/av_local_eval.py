"""Replay local-mask experiments on independent synthetic Table acts."""
import argparse
import json
from pathlib import Path
import tracemalloc
from time import perf_counter

import numpy as np

from genesis import av_local as net, av_separate as base
from scripts import av_local_train as train, av_table_transfer as transfer, av_wave_eval as dev

SEEDS = (17, 47, 97)


def models(root):
    out, runs = {}, {}
    for key in train.MODES:
        for seed in SEEDS:
            name = f"{key}-{seed}"
            folder = root/("band-"+name)
            m, actual = train.load(folder)
            r = json.loads((folder/"run.json").read_bytes())
            if (actual != seed or r["meta"]["recipe"] != key or r["count"] != 128 or
                    r["steps"] != 1000 or not r["resume_equal"]):
                raise ValueError("inconsistent run")
            out[name], runs[name] = m, r
    return out, runs


def rule(x):
    # Shared area prior plus an untuned, local 125 ms matching term.
    v = x[0, ..., 2:4]**2
    prior = np.log((v[..., 0]+.01)/(v[..., 1]+.01))
    return base.sigmoid(prior+12*(x[0, ..., 14]-x[0, ..., 15]))


def predict(method, model, panels, mix):
    if method == "area":
        history, _ = net.activity(panels, len(mix))
        spec = base.stft(mix)
        mask = np.broadcast_to(net.visual_mask(history)[:, None], spec.shape)
    elif method == "tuned":
        spec = base.stft(mix)
        v = base.visual(panels, len(mix), sr=48000)
        mask = dev.direct(v, base.sound(spec), "brightness", 1, 12, .75)
    elif method == "rule":
        spec, h, idx, x, _ = net.embed(panels, mix)
        mask = net.combine(spec, h, idx, rule(x))
    else:
        return model.separate(panels, mix, mode=method)
    return base.reconstruct(mix, spec, mask)


def one(seed, panels, mix, refs, trained, check=False):
    spec, h, idx, x, mass = net.embed(panels, mix)
    glob = x.copy()
    glob[..., 14:18] = glob[..., 10:14]
    glob[..., 18:22] = glob[..., 10:14]
    m = {"mix": dev.scores(np.stack([mix,mix]), refs).round(7).tolist()}
    residual = 0.
    def score(name, y):
        nonlocal residual
        residual = max(residual, float(abs(y.sum(0)-mix).max()))
        m[name] = dev.scores(y, refs).round(7).tolist()
    for key in ("tuned", "area", "rule"):
        score(key, predict(key, None, panels, mix))
    v = base.visual(panels, len(mix), sr=48000)
    score("brightness", base.reconstruct(mix, spec, dev.prior(v, spec, "brightness")))
    score("reference", base.reconstruct(mix, spec, dev.reference_mask(refs)))
    for name, model in trained.items():
        view = glob if name.startswith("global") else x
        mask = net.combine(spec, h, idx, model.forward(view))
        y = base.reconstruct(mix, spec, mask)
        score(name, y)
        if check:
            direct = model.separate(panels, mix, mode=name.split("-")[0])
            np.testing.assert_allclose(y, direct, atol=1e-12)
    score("initial", net.Local(17).separate(panels, mix))
    perm = np.random.default_rng(seed+77).permutation(panels.shape[1])
    score("shuffled", trained["local-17"].separate(panels[:, perm], mix))
    return dict(seed=seed, mass=mass, residual=residual, metrics=m)


def summary(rows):
    scores = {k: np.array([r["metrics"][k] for r in rows]) for k in rows[0]["metrics"]}
    delta = {k: (v[:, 0]-scores["mix"][:, 0]).mean(1) for k, v in scores.items()}
    stats = {}
    for k in ("tuned", "area", "brightness", "rule", "reference", "initial", "shuffled", *train.MODES):
        keys = [k] if k in scores else [f"{k}-{i}" for i in SEEDS]
        delta[k] = np.mean([delta[name] for name in keys], axis=0)
        stats[k] = dict(improvement=dev.paired(delta[k]), by_seed=[dev.paired(delta[n]) for n in keys],
                        snr=round(float(np.mean([scores[n][:, 1] for n in keys])), 5))
    return dict(n=len(rows), methods=stats, max_residual=max(r["residual"] for r in rows),
                min_energy_share=min(r["mass"] for r in rows),
                vs={k: dev.paired(delta["local"]-delta[k]) for k in ("global","area","tuned","rule")})


def profile(v, mix, trained, runs=24):
    all_methods = ["global", "local", "area", "tuned", "rule"]
    result = {k: dict(ms=[]) for k in all_methods}
    for i in range(runs+1):
        for method in all_methods[::(-1 if i%2 else 1)]:
            if not i:
                tracemalloc.start()
            start = perf_counter()
            predict(method, trained.get(method+"-17"), v, mix)
            elapsed = 1000*(perf_counter()-start)
            if i:
                result[method]["ms"].append(round(elapsed, 4))
            else:
                result[method]["traced_peak"] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
    for r in result.values():
        r["p50_p95"] = np.percentile(r["ms"], [50,95]).round(4).tolist()
    return result


def run(root, training, directory, out):
    entries = transfer.records(directory)
    seen = {r["act"] for r in train.training_entries(training, include_linked=True)}
    if min(r["seed"] for r in entries) < 410000 or any(r["act"] in seen for r in entries):
        raise ValueError("development overlap")
    trained, runs = models(root)
    out.mkdir(exist_ok=False, parents=True)
    result = dict(runs=runs, cases={})
    with (out/"local-observations.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for kind in train.table.KINDS:
            rows = []
            for record in entries:
                if record["kind"] != kind:
                    continue
                inputs = transfer.inputs(directory, record)
                if "profile" not in result:
                    result["profile"] = profile(*inputs[:2], trained)
                row = one(record["seed"], *inputs, trained, check=not rows)
                f.write(json.dumps(dict(render=record, **row), allow_nan=False, separators=(",", ":"))+"\n")
                rows.append(row)
            f.flush()
            result["cases"][kind] = s = summary(rows)
            print(kind, len(rows), {k:v["improvement"]["mean"] for k,v in s["methods"].items()}, flush=True)
    (out/"local-results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                          encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "training", "directory", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
