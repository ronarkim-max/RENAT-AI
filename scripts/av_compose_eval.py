"""Development scoring for unseen tables, materials and a changed operation."""
import argparse
import json
from pathlib import Path
import tracemalloc
from time import perf_counter_ns

import numpy as np

from genesis import av_compose as net
from genesis.av_relation import log_probs
from scripts import av_score as score
from scripts.av_compose_train import load


def paths(hear, ids):
    """Ordered triple of observed sounds from selected support positions."""
    return hear.argmax(-1)[np.arange(len(hear))[:, None, None], net.PATHS[ids]]


def formula(x, family):
    # Only for the control that knows the generator. Not a model feature.
    i, j, k = x.transpose(2, 0, 1)
    if family == "xor":
        return i ^ j ^ k
    return (i - j + k) % 4


def regression(v, a):
    # Per-work fit. Each query's exact pair is missing.
    flat = net.normalize(v)[0].reshape(len(v), 16, -1)
    items = np.concatenate([flat, np.ones((len(v), 16, 1))], axis=-1)
    support = items[:, :net.S]
    t = support.swapaxes(1, 2)
    beta = np.linalg.solve(t @ support + .01*np.eye(items.shape[-1]), t @ np.eye(4)[a.argmax(-1)])
    return (items[:, net.S:] @ beta).argmax(-1)


def nearest(v, a):
    flat = net.normalize(v)[0].reshape(len(v), 16, -1)
    sim = flat[:, net.S:] @ flat[:, :net.S].swapaxes(1, 2)
    return a.argmax(-1)[np.arange(len(v))[:, None], sim.argmax(-1)]


def from_attention(mix, heard, attention):
    codes = np.eye(4)[heard.argmax(-1)]
    values = codes[:, net.PATHS].reshape(len(codes), len(net.PATHS), 12)
    return mix.forward(attention @ values)[1].argmax(-1)


def report(answers, truth, pairs):
    exact = answers == truth
    passed = exact.all(axis=1)
    # Canonicalize by query coordinates to avoid rewarding shuffled order.
    query = pairs[:, net.S:]
    order = np.argsort(4*query[:, :, 0]+query[:, :, 1], axis=1)
    canonical = answers[np.arange(len(answers))[:, None], order]
    return dict(packets=int(exact.sum()), works=int(passed.sum()),
                distinct_answers=len({tuple(z) for z in canonical}),
                distinct_passing=len({tuple(z) for z in canonical[passed]}))


def compare(models, first, count, material="sine", family="cycle"):
    shared = next(iter(models.values())).shared
    if any(m.shared != shared for m in models.values()):
        raise ValueError("pass only one architecture")
    v, a, y, pairs = score.batch(first, count, material, family, four=shared)
    training = {x.tobytes() for x in score.catalogue()[:score.TRAIN]}
    tables = {x.tobytes() for x in score.catalogue(family)[first:first+count]}
    if len(tables) != count or training & tables:
        raise ValueError("training and evaluation tables must be disjoint")
    raw = net.normalize(v)[0]
    raw_similarity = net.path_scores(raw)
    raw_choice = raw_similarity.argmax(-1)
    raw_attention = np.exp(log_probs(net.SHARPNESS*raw_similarity))
    # Ground-truth coordinates enter diagnostics only. Use one-hot equality to
    # identify the exact path through the seven measured examples.
    correct = net.path_scores(np.eye(4)[pairs]).argmax(-1)
    expected = paths(a, correct)
    np.testing.assert_array_equal(formula(expected, family), y)
    results = {}
    def record(name, values):
        results[name] = report(values, y, pairs)

    record("nearest", nearest(v, a))
    record("ridge", regression(v, a))
    record("raw_rule", formula(paths(a, raw_choice), family))
    record("known_coordinates_and_rule", formula(expected, family))
    rng = np.random.default_rng([first, 503])
    order = np.argsort(rng.random(a.shape[:2]), axis=1)
    shuffled = a[np.arange(len(a))[:, None], order]
    path_counts = {"raw": int((raw_choice == correct).sum())}
    for seed, model in models.items():
        label = str(seed)
        initial = net.Composer(seed, shared=shared)
        logits, attention = model.forward(v, a)
        path_counts[label] = int(np.sum(attention.argmax(-1) == correct))
        record("trained_"+label, logits.argmax(-1))
        init, untrained = initial.forward(v, a)
        record("init_"+label, init.argmax(-1))
        record("shuffled_"+label, model.forward(v, shuffled)[0].argmax(-1))
        record("random_key_"+label, from_attention(model.mix, a, untrained))
        record("random_mix_"+label, from_attention(initial.mix, a, attention))
        record("raw_key_"+label, from_attention(model.mix, a, raw_attention))
        record("hard_raw_"+label, model.mix.forward(
            np.eye(4)[paths(a, raw_choice)].reshape(len(v), 9, 12))[1].argmax(-1))
        record("true_paths_"+label, model.mix.forward(
            np.eye(4)[expected].reshape(len(v), 9, 12))[1].argmax(-1))
    return dict(first=first, tables=len(tables), training_overlap=0,
                packets=int(y.size), material=material, family=family, results=results,
                correct_paths=path_counts, distinct_triples=len({tuple(z) for z in expected.reshape(-1, 3)}))


def costs(model):
    v, a, _, _ = score.batch(score.PILOT, 1, four=model.shared)
    def rule():
        ids = net.path_scores(net.normalize(v)[0]).argmax(-1)
        return formula(paths(a, ids), "cycle")
    methods = dict(nearest=lambda: nearest(v, a), ridge=lambda: regression(v, a),
                   raw_rule=rule, neural=lambda: model.forward(v, a))
    times, peaks = {k: [] for k in methods}, {k: [] for k in methods}
    for i in range(-10, 100):
        for key in list(methods)[::1 if i % 2 else -1]:
            t = perf_counter_ns()
            methods[key]()
            if i >= 0:
                times[key].append((perf_counter_ns()-t)/1e3)
    for _ in range(10):
        for key, fn in methods.items():
            tracemalloc.start()
            try:
                fn()
                peaks[key].append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
    return {k: dict(p50_us=round(float(np.median(times[k])), 2),
                    p95_us=round(float(np.percentile(times[k], 95)), 2),
                    traced_bytes=int(np.median(peaks[k]))) for k in methods}


def run(paths, first, count):
    if first < score.TRAIN or not 0 < count <= 1024:
        raise ValueError("development range required")
    models = {}
    for path in paths:
        model, seed = load(path)
        if seed in models:
            raise ValueError("duplicate init")
        models[seed] = model
    return dict(shared=next(iter(models.values())).shared, cost=costs(next(iter(models.values()))), comparisons=[
        compare(models, first, count, material, family)
        for material, family in (("sine", "cycle"), ("ink", "cycle"),
                                 ("stroke", "cycle"), ("sine", "xor"))])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--first", type=int, default=score.DEV)
    p.add_argument("--count", type=int, default=512)
    print(json.dumps(run(**vars(p.parse_args()))))
