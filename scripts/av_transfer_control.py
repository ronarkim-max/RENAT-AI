"""Exploratory controls on the four exchangeable timbre alternatives only."""
from itertools import permutations
import json

import numpy as np

from genesis import av_options as net
from scripts import av_options_train as training, av_quartet as score
from scripts.av_context_control import SEEDS, STARTS, COUNT, fit_lookup, index, metrics, triples


def conditions():
    for a, b in permutations((1, 2, 3), 2):
        yield f"{a}_{b}", [16*((c+a) % 4) + 4*c + ((c+b) % 4) for c in range(4)]
    l, c, r = np.indices((4, 4, 4)).reshape(3, 64)
    for name, mask in [("same", (l == c) & (r == c)), ("left_equal", (l == c) & (c != r)),
                       ("right_equal", (r == c) & (c != l))]:
        yield name, np.flatnonzero(mask).tolist()


def rename(x):
    codes = triples(x)
    names = net.timbre_names(codes)
    return np.eye(4)[names.encode(codes)].reshape(x.shape), names


def run():
    x, y = score.batch(0, score.TRAIN)
    dx, dy = (np.concatenate(z) for z in zip(*(score.batch(k, COUNT) for k in STARTS)))
    cx, train_names = rename(x)
    cy = train_names.encode(y)
    dcx, dev_names = rename(dx)
    out = {}
    for condition, keys in conditions():
        keep = ~np.isin(index(x), keys).any(1)
        novel = np.isin(index(dx), keys).any(1)
        row = out[condition] = dict(keys=keys, n=int(keep.sum()), novel=int(novel.sum()))
        for label, tx, ty, ex, names in (("raw", x[keep], y[keep], dx, None),
                                        ("renamed", cx[keep], cy[keep], dcx, dev_names)):
            seen = np.unique(index(tx))
            unseen = ~np.isin(index(ex), seen)
            runs = row[label] = dict(contexts=len(seen), unseen_works=int(unseen.any(1).sum()), seeds={})
            for seed in SEEDS:
                model = net.Options(seed)
                for _ in range(1500):
                    training.update(model, tx, ty, seed, recipe="pit")
                pred = model.forward(ex).argmax(-1)
                if names is not None:
                    pred = names.decode(pred)
                shuffle = np.argsort(np.random.default_rng(seed).random((len(ty), 4)), axis=1)
                table, _ = fit_lookup(tx, ty[np.arange(len(ty))[:, None], shuffle])
                baseline = table[index(ex)].swapaxes(1, 2)
                if names is not None:
                    baseline = np.where(baseline < 0, -1, names.decode(np.maximum(baseline, 0)))
                runs["seeds"][seed] = dict(neural=metrics(pred, dy, novel), lookup=metrics(baseline, dy, novel),
                                            weight_sha256=model.heads.param_hash())
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
