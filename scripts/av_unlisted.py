"""Development mismatches outside the four registered hypotheses.

All controls are independent synthetic copies. There is no user edit input.
"""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from genesis import av_options as net
from scripts import av_quartet as score, av_score, av_texture
from scripts.av_options_train import load


@lru_cache(maxsize=1)
def bounded_tables():
    """A fifth operation: a bounded change rather than cyclic wraparound."""
    seen = {t.tobytes() for _, group in score.catalogue() for t in group}
    result = []
    for item, (index, tables) in enumerate(score.catalogue()):
        i, j = np.random.default_rng([81617, index]).integers(4, size=2)
        t = tables[0].astype(int)
        fifth = np.clip(t[:, j, None]-t[i, j]+t[i, None, :], 0, 3).astype(np.uint8)
        if fifth.tobytes() in seen:
            continue
        seen.add(fifth.tobytes())
        fifth.flags.writeable = False
        result.append((item, fifth))
    return tuple(result)


def item(number, material="sine"):
    item_id, fifth = bounded_tables()[number]
    index, tables = score.catalogue()[item_id]
    frames, _, coords = av_score.render(index, material)
    rules = np.concatenate([tables, fifth[None]])
    target = rules[:, coords[:, 0], coords[:, 1]]
    if not (target[:, :7] == target[0, :7]).all():
        raise ValueError("support mismatch")
    # Extra negatives share all initial observations. Verify that a single
    # altered symbol or an arbitrary completion does not equal a listed law.
    rng = np.random.default_rng([7377, item_id])
    original = target[0].copy()
    for choice in rng.permutation(27):
        candidate = original.copy()
        pos = 7 + choice//3
        candidate[pos] = (candidate[pos] + 1 + choice % 3) % 4
        if not np.any((target == candidate).all(1)):
            altered = candidate
            break
    else:
        raise ValueError("no discrepant control")
    unrelated = original.copy()
    unrelated[7:] = rng.integers(4, size=9)
    if np.any((target == unrelated).all(1)):
        raise ValueError("unrelated control collision")
    target = np.vstack([target, altered, unrelated])
    audio = score.synthesize(item_id, target)
    x = score.context(frames, audio[0, :7])
    y = score.labels(audio, target)
    return x, y


def batch(first, count, material="sine"):
    if not 0 <= first < first+count <= len(bounded_tables()):
        raise ValueError("outside fifth-rule catalogue")
    return tuple(np.stack(z) for z in zip(*(item(i, material) for i in range(first, first+count))))


def test_case(options, target, order, extra, budget=3):
    # All values have been measured from synthesized PCM. Do not look at an
    # unrequested answer until after the policy has made its final decision.
    initial = net.resolve(options, lambda i: int(target[i]), budget=budget)
    heard = list(initial.observations)
    if initial.answers is None:
        return initial.status, len(heard)
    checks = [int(i) for i in order if i not in heard][:extra]
    for pos in checks:
        heard.append(pos)
        if initial.answers[pos] != target[pos]:
            return "contradiction", len(heard)
    predict = np.ones(9, bool)
    predict[heard] = False
    if not predict.any():
        return "exhausted", len(heard)
    return ("correct" if np.array_equal(initial.answers[predict], target[predict])
            else "wrong"), len(heard)


def compare(proposals, targets, first, budget=3):
    groups = ("cycle0", "cycle1", "cycle2", "xor", "bounded", "one_change", "independent")
    stats = {}
    for extra in (0, 1, 3, 5):
        result = {}
        for i, candidate in enumerate(proposals):
            order = np.random.default_rng([first+i, 461]).permutation(9)
            for name, target in zip(groups, targets[i]):
                status, spent = test_case(candidate, target, order, extra, budget)
                row = result.setdefault(name, Counter())
                row[status] += 1
                row["reads"] += spent
        stats[str(extra)] = result
    return stats


def run(path, first, count, material):
    model, seed = load(path)
    if not 0 <= first < len(bounded_tables()) or bounded_tables()[first][0] < score.TRAIN:
        raise ValueError("use development examples outside the training pool")
    x, targets = batch(first, count, material)
    ideas = model.forward(x).argmax(-1)
    return dict(seed=seed, first=first, count=count, material=material,
                groups=len(bounded_tables()), first_quartet=bounded_tables()[first][0],
                last_quartet=bounded_tables()[first+count-1][0],
                results=compare(ideas, targets, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--first", type=int, default=768)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--material", choices=("sine", "ink", "stroke"), default="sine")
    print(json.dumps(run(**vars(p.parse_args()))))
