"""Factorial control for collision data versus a learned frequency-specific gate."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from genesis import av_fusion as net, av_latent, av_separate, compile, laws, world
from scripts import av_run, av_stems as scenes, av_separate_train as base

SPEC = dict(arch=net.ARCH, factory=net.Fusion, roles=("visual", "gate"))
RECIPES = ("plain-balanced", "fusion-modal", "fusion-balanced")


def load(folder):
    return av_run.load(folder, **SPEC)


def example(seed, *, recipe):
    if recipe not in RECIPES or not scenes.START <= seed < scenes.LIMIT:
        raise ValueError("unknown recipe or non-training input")
    kind = "unison" if recipe.endswith("balanced") and seed % 4 == 0 else "modal"
    sound_fn = net.envelopes if recipe.startswith("fusion") else None
    return base.example(seed, kind=kind, sound_fn=sound_fn)


def update(model, pixels, audio, power, seed):
    rng = np.random.default_rng([seed, model.visual.step])
    ids = rng.choice(len(audio), 8, replace=False)
    loss, v, g = model.forward(pixels[ids], audio[ids], power[ids])
    if not np.isfinite(loss) or not all(np.isfinite(a).all() for a in (*v.values(), *g.values())):
        raise ValueError("invalid gradient")
    model.visual.adam_step(v, lr=.005)
    model.gate.adam_step(g, lr=.005)
    return (float(loss),)


def train(folder, recipe="fusion-balanced", seed=17, count=128, steps=500):
    if recipe not in RECIPES:
        raise ValueError("unknown recipe")
    fused = recipe.startswith("fusion")
    spec = SPEC if fused else base.SPEC
    data = partial(base.data, sample=partial(example, recipe=recipe), recipe=recipe,
                   family="synthetic-modal-particles-v1")
    return av_run.train(folder, seed, count, steps, **spec, recipe=recipe, data=data,
                        update=update if fused else base.update,
                        sources=[__file__, net.__file__, av_latent.__file__, base.__file__,
                                 av_separate.__file__, scenes.__file__, world.__file__,
                                 compile.__file__, laws.__file__])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--recipe", choices=RECIPES, default="fusion-balanced")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--steps", type=int, default=500)
    print(json.dumps(train(**vars(p.parse_args()))))
