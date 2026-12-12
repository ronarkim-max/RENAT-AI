"""Train a shared relation model on paired signals without supplying offsets."""
import argparse
import json
from pathlib import Path

import numpy as np

from genesis import av_latent, av_relation as net
from scripts import av_pair_train, av_texture, av_run


def update(model, video, audio, seed):
    if model.symbol.step != model.clock.step:
        raise ValueError("step mismatch")
    rng = np.random.default_rng([seed, model.symbol.step])
    idx = rng.choice(len(video), 8, replace=False)
    return model.step(video[idx], audio[idx])


SPEC = dict(arch=net.ARCH, factory=net.Relation, roles=("symbol", "clock"))


def load(folder):
    return av_run.load(folder, **SPEC)


def data(folder, count):
    # Use eligible simulations. Discard the simulated offsets.
    (v, a, _), manifest = av_pair_train.manifest_data(folder, count, "rates")
    return (v, a), manifest


def train(folder, seed=17, count=512, steps=500):
    return av_run.train(folder, seed, count, steps, **SPEC, recipe="latent-interval-offset",
                        data=data, update=update, sources=[__file__, net.__file__, av_latent.__file__,
                                                          av_pair_train.__file__, av_texture.__file__])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=17)
    print(json.dumps(train(**vars(p.parse_args()))))
