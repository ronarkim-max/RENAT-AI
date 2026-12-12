"""Measure distinct options and the additional observations needed to decide."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

import numpy as np

from genesis import av_options as net
from scripts import av_quartet as score, av_texture as sensory
from scripts.av_options_train import load


def oracle(context):
    """Know all four rules, but not which generated the current work."""
    left, center, right = context.reshape(len(context), 9, 3, 4).argmax(-1).transpose(2, 0, 1)
    return score.alternatives(left, center, right).swapaxes(0, 1)


def coverage(predictions, truth):
    exact = (predictions[:, :, None, :] == truth[:, None, :, :]).all(-1)
    count = exact.any(1).sum(1)
    unique = [len({tuple(x) for x in group}) for group in predictions]
    return dict(complete_sets=int((count == 4).sum()), available=int(count.sum()),
                forced_first=int(exact[:, 0].sum()), distinct_hypotheses=sum(unique),
                min_hypotheses=min(unique),
                distinct_passing=len({tuple(t) for t in truth[exact.any(1)]}))


def best(candidates, truth, first, budget, random):
    stat = Counter(correct=0, wrong=0, abstain=0, reads=0, predicted=0, packet_hits=0)
    distinct_passing = set()
    for n, options in enumerate(candidates):
        order = np.random.default_rng([first+n, 358]).permutation(9) if random else None
        for target in truth[n]:
            # Repeat policies on the same measured packet classes. The model
            # and acquisition policy do not receive the unqueried labels.
            result = net.resolve(options, lambda i: int(target[i]), budget=budget, order=order)
            stat["reads"] += len(result.observations)
            stat["max_reads"] = max(stat["max_reads"], len(result.observations))
            if result.answers is None:
                stat["abstain"] += 1
                stat[result.status] += 1
                continue
            valid = result.answers != -1
            if int(valid.sum()) + len(result.observations) != 9:
                raise AssertionError("queried packet counted as a prediction")
            passed = (target[valid] == result.answers[valid])
            stat["predicted"] += int(valid.sum())
            stat["packet_hits"] += int(passed.sum())
            stat["correct" if passed.all() else "wrong"] += 1
            if passed.all():
                distinct_passing.add(tuple(result.answers))
    stat["distinct_passing"] = len(distinct_passing)
    return stat


def compare(model_paths, first, count, material):
    x, truth = score.batch(first, count, material)
    predictions = {"all_rules": oracle(x)}
    for path in model_paths:
        m, seed = load(path)
        recipe = m.heads.meta["recipe"]
        name = f"{recipe}_{seed}"
        if name in predictions:
            raise ValueError("duplicate run")
        predictions[name] = m.forward(x).argmax(-1)
        if "init" not in predictions:
            predictions["init"] = net.Options(seed).forward(x).argmax(-1)
    scores = {}
    for name, options in predictions.items():
        scores[name] = dict(coverage=coverage(options, truth),
                            active=[best(options, truth, first, b, False) for b in range(4)],
                            random=[best(options, truth, first, b, True) for b in range(1, 4)])
    return dict(first=first, count=count, material=material, works=count*4, scores=scores)


def timing(model, first):
    frames, audio, _ = score.render(first)
    x = score.context(frames, audio[0, :7])
    def predict():
        return model.forward(x[None])[0].argmax(-1)

    def decide():
        # A real single-packet FFT for each of this policy's requests.
        def read(i):
            return int(sensory.harmonic_features(audio[0, i+7])[0].argmax())
        context = score.context(frames, audio[0, :7])
        options = model.forward(context[None])[0].argmax(-1)
        return net.resolve(options, read, budget=3)

    results = {}
    for name, fn in (("neural", predict), ("with_observation", decide)):
        times, sizes = [], []
        for i in range(-10, 100):
            start = perf_counter_ns()
            fn()
            if i >= 0:
                times.append((perf_counter_ns()-start)/1e3)
        for _ in range(10):
            tracemalloc.start()
            try:
                fn()
                sizes.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        results[name] = dict(p50_us=round(float(np.median(times)), 2),
                             p95_us=round(float(np.percentile(times, 95)), 2),
                             peak_bytes=int(np.median(sizes)))
    results["example_reads"] = len(decide().observations)
    return results


def run(paths, first, count, material):
    if first < score.TRAIN or not 1 <= count <= 512 or first+count > score.LIMIT:
        raise ValueError("invalid development range")
    groups = score.catalogue()
    train = {t.tobytes() for _, tables in groups[:score.TRAIN] for t in tables}
    test = {t.tobytes() for _, tables in groups[first:first+count] for t in tables}
    if len(test) != 4*count or train & test:
        raise AssertionError("ambiguous split")
    return dict(cost=timing(load(paths[0])[0], first), training_overlap=0,
                distinct_tables=len(test), **compare(paths, first, count, material))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--first", type=int, default=score.DEV)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--material", choices=("sine", "ink", "stroke"), default="sine")
    print(json.dumps(run(**vars(p.parse_args()))))
