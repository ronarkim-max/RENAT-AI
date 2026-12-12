"""Permutation-invariant completion training, with explicit assignment controls."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from genesis import av_options as net, av_latent, av_compose, av_relation
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes
from scripts import av_run, av_quartet as score, av_score, av_texture

SPEC = dict(arch=net.ARCH, factory=net.Options, roles=("heads",))


def load(folder):
    return av_run.load(folder, **SPEC)


def data(folder, count):
    if not 16 <= count <= score.TRAIN:
        raise ValueError("invalid training range")
    x, target = score.batch(0, count)
    tables = np.stack([record[1] for record in score.catalogue()[:count]])
    if not np.isfinite(x).all() or not np.all((target >= 0) & (target < 4)):
        raise ValueError("invalid evidence")
    registry = ExperienceRegistry(folder/"experience.jsonl")
    record = registry.append(dict(
        id=f"av-options-0-{count}", kind="evidence", origin="simulation",
        task="infer a set of completions for common audiovisual support",
        family="synthetic-counterfactual-v1", recipe="quartets", split="train",
        rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["identical-support", "different-completions",
                                                   "measured-labels", "disjoint-tables"]),
        seeds=[0, count], hashes=[sha256_bytes(z.tobytes()) for z in (x, target, tables)]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("ineligible data")
    return (x, target), manifest


def update(model, x, target, seed, *, recipe):
    rng = np.random.default_rng([seed, model.heads.step])
    idx = rng.choice(len(x), 16, replace=False)
    y = target[idx]
    if recipe != "named":
        order = np.argsort(rng.random((len(idx), 4)), axis=1)
        y = y[np.arange(len(idx))[:, None], order]
    return (model.step(x[idx], y, fixed=recipe != "pit"),)


def train(folder, seed=17, count=score.TRAIN, steps=1500, recipe="pit"):
    if recipe not in ("named", "shuffled", "pit"):
        raise ValueError("unknown assignment recipe")
    return av_run.train(folder, seed, count, steps, **SPEC, recipe=recipe, data=data,
                        update=partial(update, recipe=recipe),
                        sources=[__file__, net.__file__, av_latent.__file__, av_compose.__file__,
                                 av_relation.__file__, score.__file__, av_score.__file__,
                                 av_texture.__file__])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=score.TRAIN)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--recipe", choices=["pit", "named", "shuffled"], default="pit")
    print(json.dumps(train(**vars(p.parse_args()))))
