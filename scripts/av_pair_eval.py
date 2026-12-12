"""Paired development evaluation. No calls to locked evaluators or live models."""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import av_latent as net, av_timing, works, world
from genesis.compile import compile_plan, media_kinds
from genesis.nn import TinyNet
from scripts.av_timing_dev import accents, noisy_accents, decode


def load(folder):
    run = json.loads((folder / "run.json").read_text())
    seed = run["meta"]["seed"]
    pair = net.Pair(seed)
    for key in ("video", "audio"):
        t = TinyNet.load(folder / (key + ".npz"), run["checkpoints"][key])
        if t.meta != dict(run["meta"], modality=key) or t.meta["arch"] != net.ARCH:
            raise ValueError("incompatible checkpoint")
        setattr(pair, key, t)
    return pair, seed


def examples(first, count, encoded):
    for i in range(count):
        for group, seed in [("noisy", first+i), ("independent", first+count+i), ("clean", first+2*count+i)]:
            if group == "clean":
                plan, lag = accents(seed, None), None
            else:
                plan, lag = noisy_accents(seed, control=group == "independent")
            doc = compile_plan(plan, seed=seed, duration_s=6)
            res = world.execute(doc)
            f = res["outputs"]["p.frames"]
            a = works._mix(res, media_kinds(plan), doc["edges"])
            yield group, f, a, lag
            if group == "noisy":
                yield "reversed", f, a[::-1], None
                if i < encoded:
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "test.mp4"
                        world.render_mp4(f, a, 24, 22050, path)
                        yield "decoded", *decode(path), lag


def outcome(got, lag):
    if got is None:
        return "abstain"
    if lag is None:
        return "false_match"
    return "exact" if got == lag else "wrong"


def evaluate(folder, first, count, encoded, threshold, margin, compare=()):
    if first < 0 or count < 1 or first + 3*count+1000 >= 100000 or not 0 <= encoded <= count:
        raise ValueError("invalid development range")
    pair, seed = load(folder)
    initial = net.Pair(seed)
    others = {}
    for path in compare:
        model, other_seed = load(path)
        if other_seed != seed:
            raise ValueError("unpaired initialization")
        others[model.video.meta["recipe"]] = model
    result = {}
    times = {"algorithm": [], "neural": []}
    for group, f, a, lag in examples(first, count, encoded):
        bucket = result.setdefault(group, {})
        def add(name, outcome):
            bucket.setdefault(name, Counter())[outcome] += 1
        before = perf_counter()
        base = av_timing.observe(f, a, 24, 22050)["lag_frames"]
        mid = perf_counter()
        v, s = net.features(f, a)
        v, s = v[None], s[None]
        scores = pair.forward(v, s)[0]
        found = net.decide(scores, threshold, margin)
        end = perf_counter()
        times["algorithm"].append((mid-before)*1000)
        times["neural"].append((end-mid)*1000)
        add("algorithm", outcome(base, lag))
        add("trained", outcome(found, lag))
        add("transition", outcome(base, lag) + "/" + outcome(found, lag))
        for name, model in [("initial", initial), *others.items()]:
            raw = model.forward(v, s)[0]
            add(name, outcome(net.decide(raw, threshold, margin), lag))
            if lag is not None:
                add(name+"_forced", outcome(int(raw.argmax()) - net.RADIUS, lag))
        if lag is not None:
            for name, z in [("trained", scores),
                            ("no_audio", pair.forward(v, np.zeros_like(s))[0]),
                            ("no_video", pair.forward(np.zeros_like(v), s)[0])]:
                add(name+"_forced", outcome(int(z.argmax()) - net.RADIUS, lag))
                if name.startswith("no_"):
                    add(name, outcome(net.decide(z, threshold, margin), lag))
            # Same input channels, simple linear readout: luma rises vs mean RMS.
            x = np.maximum(0, v[0, 2:, 0]-v[0, :-2, 0])
            y = s[0].mean(1)[2:]
            segments = np.lib.stride_tricks.sliding_window_view(y, len(x)-2*net.RADIUS)
            cs = np.corrcoef(np.vstack([x[net.RADIUS:-net.RADIUS], segments]))[0, 1:]
            add("linear_forced", outcome(int(cs.argmax())-net.RADIUS, lag))
    return dict(recipe=pair.video.meta["recipe"], seed=seed, first=first, count=count, encoded=encoded, threshold=threshold, margin=margin,
                result=result, ms={k:np.percentile(v,[50,95]).round(4).tolist() for k,v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--first", type=int, default=60000)
    parser.add_argument("--encoded", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=.72)
    parser.add_argument("--margin", type=float, default=.10)
    parser.add_argument("--compare", nargs="*", type=Path, default=[])
    print(json.dumps(evaluate(**vars(parser.parse_args()))))

