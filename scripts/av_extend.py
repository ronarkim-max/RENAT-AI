"""Train isolated readouts on measured scores missed by the frozen four heads.

Never modifies the parent, training queue or default model. The novelty filter
selects synthetic observations. It never supplies model outputs as labels.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from genesis import av_latent, av_options, av_relation, nn
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes
from scripts import av_options_train, av_quartet, av_run, av_score, av_texture, av_unlisted

ARCH = "genesis-av-extension/0.1"
START = 1152
TRAIN = 128
DEV = 1280
MODES = ("frozen", "random", "fresh", "warm")


class Extension:
    def __init__(self, seed, parent, mode):
        if mode not in MODES:
            raise ValueError("unknown adapter")
        self.extra = nn.TinyNet(4, 0, hidden=64, seed=seed+101, dim=12)
        if mode in ("frozen", "warm"):
            for k in ("W1", "b1"):
                self.extra.p[k][:] = parent.heads.p[k]
        if mode in ("frozen", "random"):
            self.extra.frozen = {"W1", "b1"}

    def predict(self, x):
        return self.extra.forward(x)[1].argmax(-1)


def unaccounted(parent, x, sounds):
    """Select one real mismatching score per clean five-way simulation group."""
    if sounds.shape != (len(x), 5, 9):
        raise ValueError("expected five measured sequences")
    old = parent.forward(x).argmax(-1)
    equal = (sounds[:, :, None, :] == old[:, None, :, :]).all(-1)
    match = equal.any(-1)
    if not np.all(match.sum(-1) == 4) or not np.all(equal.sum(1) == 1):
        raise ValueError("novelty gate requires exactly one unresolved sequence")
    return sounds[np.arange(len(x)), (~match).argmax(-1)]


def training_pool(parent, count):
    if not 1 <= count <= TRAIN:
        raise ValueError("outside extension training pool")
    x, measured = av_unlisted.batch(START, count)
    order = np.argsort(np.random.default_rng(3961).random((count, 5)), axis=1)
    unordered = measured[np.arange(count)[:, None], order]
    return x, unaccounted(parent, x, unordered)


def data(folder, count, *, pool, positions):
    x, y = (a[:count] for a in pool)
    positions = tuple(int(i) for i in positions)
    if (len(set(positions)) != count or len(positions) != count or
            any(i < START or i >= DEV for i in positions)):
        raise ValueError("invalid training indices")
    if len(x) != count or not np.isfinite(x).all() or not np.all((y >= 0) & (y < 4)):
        raise ValueError("invalid extension input")
    registry = ExperienceRegistry(folder/"experience.jsonl")
    record = registry.append(dict(
        id=f"av-extension-{positions[0]}-{count}", kind="evidence", origin="simulation",
        task="add a sound completion for the unexplained simulation in each group",
        family="synthetic-counterfactual-v2", recipe="one-unmatched", split="train",
        rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["distinct-tables", "one-unmatched",
                                                   "measured-labels", "finite"]),
        seeds=[min(positions), max(positions)+1], indices=positions, hashes=[sha256_bytes(z.tobytes()) for z in (x, y)]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("ineligible")
    return (x, y), manifest


def update(model, x, y, seed):
    rng = np.random.default_rng([seed, model.extra.step])
    idx = rng.choice(len(x), min(16, len(x)), replace=False)
    a, targets = x[idx], np.eye(4)[y[idx]]
    h, out = model.extra.forward(a)
    lp = av_relation.log_probs(out)
    loss = -(lp*targets).sum()/y[idx].size
    grad = av_latent._tower_grad(model.extra, a, h, (np.exp(lp)-targets)/y[idx].size)
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grad.values()):
        raise ValueError("invalid gradient")
    model.extra.adam_step(grad, lr=.015)
    return (float(loss),)


def spec(parent, mode):
    return dict(arch=ARCH, factory=partial(Extension, parent=parent, mode=mode), roles=("extra",))


def train(parent, folder, mode, pool, count, steps, positions=None):
    if positions is None:
        positions = range(START, START+count)
    digest = parent.heads.param_hash()
    seed = parent.heads.meta["seed"]
    result = av_run.train(folder, seed, count, steps, **spec(parent, mode),
                          recipe=mode+"-"+digest, data=partial(data, pool=pool, positions=positions), update=update,
                          sources=[__file__, av_options.__file__, av_latent.__file__, av_relation.__file__,
                                   av_score.__file__, av_unlisted.__file__, av_quartet.__file__,
                                   av_texture.__file__])
    if digest != parent.heads.param_hash():
        raise ValueError("parent changed")
    return result


def load(folder, parent, mode):
    model, seed = av_run.load(folder, **spec(parent, mode))
    if (model.extra.meta["recipe"] != mode+"-"+parent.heads.param_hash()
            or seed != parent.heads.meta["seed"]):
        raise ValueError("wrong parent")
    if mode in ("frozen", "random"):
        fresh = Extension(seed, parent, mode)
        if model.extra.frozen != fresh.extra.frozen or not all(
                np.array_equal(model.extra.p[k], fresh.extra.p[k]) for k in ("W1", "b1")):
            raise ValueError("frozen layer changed")
    return model


def run(path, folder, counts, modes, steps):
    parent, seed = av_options_train.load(path)
    if parent.heads.meta["recipe"] != "pit" or len(set(counts)) != len(counts):
        raise ValueError("expected a PIT parent and distinct counts")
    folder.mkdir(parents=True, exist_ok=False)
    pool = training_pool(parent, max(counts))
    result = []
    for count in counts:
        for mode in modes:
            child = folder/f"{mode}-{count}"
            record = train(parent, child, mode, pool, count, steps)
            model = load(child, parent, mode)
            trained = sum(w.size for k, w in model.extra.p.items() if k not in model.extra.frozen)
            result.append(dict(mode=mode, count=count, params=trained, train_s=record["train_s"],
                               digest=model.extra.param_hash(), resumed=record["resume_equal"]))
    return dict(parent=parent.heads.param_hash(), seed=seed, runs=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--counts", type=int, nargs="+", default=[2, 8, 32, 128])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--steps", type=int, default=256)
    print(json.dumps(run(**vars(p.parse_args()))))
