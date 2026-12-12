"""Transfer check: match a texture to one of four equal-RMS soundtracks.

Report identification, delay, and both together. No locked data or live server.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from genesis import av_latent as net, av_timing
from scripts import av_texture as task
from scripts.av_pair_eval import load
from scripts.av_pair_train import simulation


def standard(x):
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-7)


def linear_fit(count=512):
    # Supervised least squares at the known training lag, same texture seeds.
    gram = np.eye(3)*1e-4
    cross = np.zeros((3, 4))
    for i in range(count):
        v, a, target = task.example(100000+i)
        x = standard(v)[net.RADIUS:-net.RADIUS]
        y = standard(a)[target:target+len(x)]
        gram += x.T @ x
        cross += x.T @ y
    return np.linalg.solve(gram, cross)


def linear_scores(v, a, w):
    x = standard(v)[net.RADIUS:-net.RADIUS] @ w
    y = np.lib.stride_tricks.sliding_window_view(standard(a), len(x), axis=0).swapaxes(1, 2)
    return np.einsum("td,ltd->l", net._unit(x)[0], net._unit(y)[0])


def record(bucket, scores, correct, lag):
    track = int(scores.max(axis=1).argmax())
    chosen = int(scores[track].argmax()) - net.RADIUS
    bucket["track"] += int(track == correct)
    bucket["lag_given_track"] += int(scores[correct].argmax() - net.RADIUS == lag)
    bucket["joint"] += int(track == correct and chosen == lag)


def run(paths, count, first):
    if not 0 < count <= 2048 or first < 0 or first+count >= 100000:
        raise ValueError("invalid development range")
    models = {}
    for path in paths:
        model, seed = load(path)
        if "initial" not in models:
            models["initial"] = net.Pair(seed)
            init_seed = seed
        if seed != init_seed:
            raise ValueError("different initialization")
        models[model.video.meta["recipe"]] = model
    if "mixed" not in models:
        raise ValueError("include the mixed baseline to test visual shuffling")
    weights = linear_fit()
    stats = {name:Counter() for name in [*models, "linear", "shuffled_visual"]}
    if "replay" in models:
        stats["shuffled_replay"] = Counter()
    pulse = {name:Counter() for name in models}
    largest_rms_gap = 0.
    quiet = 0
    for i in range(count):
        seed = first+i
        f, tracks, lag = task.render(seed, variants=4)
        rms = np.sqrt((np.asarray(tracks).reshape(4, task.N, -1)**2).mean(axis=-1))
        largest_rms_gap = max(largest_rms_gap, float(np.ptp(rms)))
        observed = av_timing.observe(f, tracks[0], task.FPS, task.SR)
        quiet += int(observed["status"] == "quiet")
        rng = np.random.default_rng([seed, 701])
        order = rng.permutation(4)
        correct = int(np.flatnonzero(order == 0)[0])
        v, a = [np.stack(t) for t in zip(*(task.features(f, tracks[j]) for j in order))]
        ls = np.stack([linear_scores(x, y, weights) for x, y in zip(v, a)])
        record(stats["linear"], ls, correct, lag)
        for name, model in models.items():
            record(stats[name], model.forward(v, a), correct, lag)
        permuted = v[:, rng.permutation(task.N)]
        record(stats["shuffled_visual"], models["mixed"].forward(permuted, a), correct, lag)
        if "replay" in models:
            record(stats["shuffled_replay"], models["replay"].forward(permuted, a), correct, lag)
        # Irregular timing with no texture. Evaluate the same weights without retraining.
        x, y, target = simulation(seed)
        for name, model in models.items():
            z = model.forward(x[None], y[None])[0]
            got = net.decide(z, .60, .20)
            pulse[name]["forced"] += int(z.argmax() == target)
            pulse[name]["exact"] += int(got == target - net.RADIUS)
            pulse[name]["wrong"] += int(got is not None and got != target - net.RADIUS)
    return dict(first=first, count=count, max_rms_gap=largest_rms_gap, quiet=quiet,
                texture=stats, irregular=pulse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--first", type=int, default=80000)
    print(json.dumps(run(**vars(parser.parse_args()))))

