"""Counterfactual scores. Only this simulator and its controls know the laws."""
from functools import lru_cache

import numpy as np

from genesis import av_options as net
from scripts import av_score as score, av_texture as sensory

PERMUTATIONS = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]])
TRAIN = 512
PILOT = 512
DEV = 640
LIMIT = 1536


def alternatives(left, center, right):
    """Three differently named four-cycles and one group with no four-cycle."""
    outputs = []
    for p in PERMUTATIONS:
        out = (p[left] - p[center] + p[right]) % 4
        outputs.append(np.argsort(p)[out])
    outputs.append(left ^ center ^ right)
    return np.stack(outputs)


@lru_cache(maxsize=1)
def catalogue():
    # Never reuse a table from the preceding composition study. A complete
    # table belongs to one quartet only, even across pilot/development ranges.
    seen = {x.tobytes() for family in ("cycle", "xor") for x in score.catalogue(family)[:3112]}
    catalogue = []
    for index in range(4096, len(score.catalogue())):
        t = score.catalogue()[index]
        i, j = np.random.default_rng([81617, index]).integers(4, size=2)
        tables = alternatives(t[:, j, None], t[i, j], t[i, None, :]).astype(np.uint8)
        ids = {x.tobytes() for x in tables}
        if len(ids) != 4 or ids & seen:
            continue
        seen |= ids
        tables.flags.writeable = False
        catalogue.append((index, tables))
        if len(catalogue) == LIMIT:
            return tuple(catalogue)
    raise RuntimeError("not enough disjoint tables")


def render(item, material="sine"):
    if not 0 <= item < LIMIT:
        raise ValueError("invalid quartet")
    index, tables = catalogue()[item]
    frames, _, coords = score.render(index, material)
    truth = tables[:, coords[:, 0], coords[:, 1]]
    audio = synthesize(item, truth)
    if (not (audio[:, :7] == audio[0, :7]).all()
            or len({row.tobytes() for row in truth[:, 7:]}) != 4):
        raise ValueError("counterfactual support leaked")
    return frames, audio, truth


def synthesize(item, truth):
    rng = np.random.default_rng([92209, item])
    tones = sensory.tone_bank(int(rng.integers(8, 14)) * sensory.FPS)
    gains = rng.uniform(.6, 1.2, size=(16, 1))
    noise = rng.normal(0, .004, size=(16, sensory.SAMPLES))
    return tones[truth]*gains + noise


def context(frames, heard):
    v, a = score.observe(frames, heard, four=True)
    return net.retrieve(v[None], a[None])[0]


def labels(audio, truth):
    measured = sensory.harmonic_features(audio[:, 7:].ravel()).argmax(-1).reshape(len(truth), 9)
    if not np.array_equal(measured, truth[:, 7:]):
        raise ValueError("failed label measurement")
    return measured


def example(item, material="sine"):
    f, audio, truth = render(item, material)
    return context(f, audio[0, :7]), labels(audio, truth)


def batch(start, count, material="sine"):
    return tuple(np.stack(x) for x in zip(*(
        example(i, material) for i in range(start, start+count))))
