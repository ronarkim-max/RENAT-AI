"""Episodic learning on self-rendered audiovisual scores. CPU only."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from genesis import av_compose as net, av_latent, av_relation
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes
from scripts import av_run, av_score as score, av_texture

SPEC = dict(arch=net.ARCH, factory=net.Composer, roles=("key", "mix"))


SHARED = dict(arch=net.SHARED_ARCH, factory=partial(net.Composer, shared=True),
              roles=("key", "mix"))


def load(folder):
    run = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    spec = SHARED if run["meta"]["arch"] == net.SHARED_ARCH else SPEC
    return av_run.load(folder, **spec)


def data(folder, count, *, shared=False):
    if not 16 <= count <= score.TRAIN:
        raise ValueError("invalid training split")
    v, heard, wanted, _ = score.batch(0, count, four=shared)
    if (not np.isfinite(v).all() or not np.isfinite(heard).all()
            or not np.all(heard.max(axis=-1) >= .6)):
        raise ValueError("invalid observations")
    arrays = (v, heard, wanted)
    catalogue = score.catalogue()[:count]
    if len({t.tobytes() for t in catalogue}) != count:
        raise ValueError("duplicate score")
    registry = ExperienceRegistry(folder/"experience.jsonl")
    record = registry.append(dict(
        id=f"av-composition-0-{count}", kind="evidence", origin="simulation",
        task="infer the unheard combinations of each audiovisual score",
        family="synthetic-composition-v1", recipe="ordered-panels", split="train",
        rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["finite", "measured-labels", "distinct-tables"]),
        seeds=[0, count], hashes=[sha256_bytes(x.tobytes()) for x in (*arrays, catalogue)]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("ineligible examples")
    return arrays, manifest


def update(model, v, heard, wanted, seed):
    if model.key.step != model.mix.step:
        raise ValueError("step mismatch")
    rng = np.random.default_rng([seed, model.key.step])
    idx = rng.choice(len(v), 16, replace=False)
    return (model.step(v[idx], heard[idx], wanted[idx]),)


def train(folder, seed=17, count=score.TRAIN, steps=1000, shared=False):
    return av_run.train(folder, seed, count, steps, **(SHARED if shared else SPEC),
                        recipe="shared-orientation" if shared else "ordered-panels",
                        data=partial(data, shared=shared), update=update,
                        sources=[__file__, net.__file__, av_latent.__file__,
                                                          av_relation.__file__, score.__file__,
                                                          av_texture.__file__])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=score.TRAIN)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--shared", action="store_true")
    print(json.dumps(train(**vars(p.parse_args()))))
