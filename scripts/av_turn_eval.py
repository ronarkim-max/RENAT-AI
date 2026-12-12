"""Can a five-frame encoder infer a change of direction, not just position?"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from genesis import av_latent as net
from scripts import av_texture as task
from scripts.av_pair_eval import load
from scripts.av_binding_eval import standard, linear_scores, record


def design(video, quadratic):
    x = net.windows(video[None])[0]
    if not quadratic:
        return x
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack([x, x[:, i]*x[:, j]])


def regressions(rates=False):
    """Same training observations. Give least squares the true alignment."""
    gram = np.eye(135)*1e-4
    cross = np.zeros((135, 4))
    for seed in range(100000, 100512):
        dwell = (1, 2, 4)[(seed - 100000) % 3] if rates else 2
        video, audio, target = task.example(seed, turns=True, dwell=dwell)
        x = design(video, True)[net.RADIUS:-net.RADIUS]
        y = standard(audio)[target+2:target+2+len(x)]
        gram += x.T @ x
        cross += x.T @ y
    return np.linalg.solve(gram[:15, :15], cross[:15]), np.linalg.solve(gram, cross)


def known_rule(v, dwell):
    # Oracle with the *true* artistic law, geometry, and dwell, no labels.
    angle = np.select([v[:, 0] < 1e-7, v[:, 1] < 1e-7, v[:, 2] < 1e-7], [0, 2, 3], 1)
    delta = (angle[dwell:] - angle[:-dwell]) % 4
    return np.eye(4)[np.pad(delta, (dwell, 0), mode="edge")]


def run(paths, count, first, dwells):
    if not 0 < count <= 2048 or first < 0 or first + count >= 100000:
        raise ValueError("invalid development range")
    models = {}
    recipes = set()
    for path in paths:
        model, seed = load(path)
        recipes.add(model.video.meta["recipe"])
        if recipes - {"turns", "rates", "joint"} or len(recipes) != 1 or seed in models:
            raise ValueError("pass distinct turns runs")
        models[seed] = model
    recipe = recipes.pop()
    linear, quadratic = regressions(recipe in ("rates", "joint"))
    report = {}
    for dwell in dwells:
        counters = {}
        for seed in range(first, first+count):
            frames, tracks, lag = task.render(seed, variants=4, turns=True, dwell=dwell)
            rng = np.random.default_rng([seed, 9001])
            order = rng.permutation(4)
            truth = int(np.flatnonzero(order == 0)[0])
            v, a = [np.stack(z) for z in zip(*(task.features(frames, tracks[j]) for j in order))]

            def score(name, scores):
                record(counters.setdefault(name, Counter()), scores, truth, lag)

            scores = lambda x, y: np.stack([linear_scores(x, track, np.eye(4)) for track in y])
            score("linear", scores(design(v[0], False) @ linear, a[:, 2:-2]))
            score("quadratic", scores(design(v[0], True) @ quadratic, a[:, 2:-2]))
            score("known_rule", scores(known_rule(v[0], dwell), a))
            shuffled = v[:, rng.permutation(task.N)]
            for init, model in models.items():
                score(f"init_{init}", net.Pair(init).forward(v, a))
                score(f"trained_{init}", model.forward(v, a))
                score(f"shuffled_{init}", model.forward(shuffled, a))
        report[str(dwell)] = counters
    return dict(recipe=recipe, first=first, count=count, by_frames_per_step=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--first", type=int, default=85000)
    parser.add_argument("--dwells", type=int, nargs="+", default=[2, 1, 3, 4])
    print(json.dumps(run(**vars(parser.parse_args()))))

