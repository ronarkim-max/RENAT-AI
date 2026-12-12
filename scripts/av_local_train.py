"""Measure short-window evidence at a fixed parameter and training budget."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from genesis import av_latent, av_separate as base, av_local as net
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes, sha256_obj
from scripts import av_run, av_table_mixtures as table, av_table_transfer as transfer

SPEC = dict(arch=net.ARCH, factory=net.Local, roles=net.ROLES)
EXAMPLES = 512
MODES = ("global", "local")


def load(folder):
    return av_run.load(folder, **SPEC)


def training_entries(root, n=32, *, include_linked=False):
    if not 1 <= n <= 200:
        raise ValueError("bad training count")
    records = [json.loads(line) for line in (root/"manifest.jsonl").read_bytes().splitlines()]
    by_seed = {r["seed"]: r for r in records}
    if len(by_seed) != len(records):
        raise ValueError("duplicate input")
    selected = []
    for k, kind in enumerate(table.KINDS):
        if kind == "linked" and not include_linked:
            continue
        for i in range(n):
            r = by_seed.get(table.TRAIN+1000*k+i)
            if (not r or r["kind"] != kind or r["origin"] != "ai:dev-external(codex)"
                    or r["sr"] != table.SR or r["fps"] != table.FPS):
                raise ValueError("missing or invalid training render")
            selected.append(r)
    return selected


def sample(panels, mix, stems, seed, mode):
    _, _, idx, x, _ = net.embed(panels, mix, mode=mode)
    power = np.stack([np.abs(base.stft(s)[:, idx])**2 for s in stems])
    mass = power.sum(0).ravel()
    rng = np.random.default_rng([seed, 572])
    take = rng.choice(len(mass), EXAMPLES, replace=True, p=mass/mass.sum())
    y = power[0].ravel()[take]/mass[take]
    return x.reshape(2, -1, net.WIDTH)[:, take], y


def data(folder, count, *, root, mode):
    if count%4 or mode not in MODES:
        raise ValueError("equal counts per training family required")
    records = training_entries(root, count//4)
    x = np.empty((2, count, EXAMPLES, net.WIDTH))
    target = np.empty((count, EXAMPLES))
    for i, r in enumerate(records):
        obs = transfer.inputs(root, r)
        x[:, i], target[i] = sample(*obs, r["seed"], mode)
    if not np.isfinite(x).all() or not np.all((target >= 0) & (target <= 1)):
        raise ValueError("invalid local data")
    registry = ExperienceRegistry(folder/"experience.jsonl")
    record = registry.append(dict(
        id=f"av-local-{mode}-{count}", kind="evidence", origin="simulation",
        task="learn source order from Table pixels and the mixed waveform",
        family="generated-sweep-tube-v1", recipe=mode, split="train",
        rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["render-digests", "mixture", "train-range"]),
        seeds=[r["seed"] for r in records],
        hashes=[sha256_obj([[r["act"], *r["sha256"]] for r in records]),
                sha256_bytes(x.tobytes()), sha256_bytes(target.tobytes())]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("training not allowed")
    return (x.reshape(2, -1, net.WIDTH), target.reshape(-1)), manifest


def update(model, x, y, seed):
    rng = np.random.default_rng([seed, model.masker.step])
    idx = rng.choice(len(y), 768, replace=False)
    loss, grad = model.forward(x[:, idx], y[idx])
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grad.values()):
        raise ValueError("invalid gradient")
    model.masker.adam_step(grad, lr=.007)
    return (float(loss),)


def train(root, folder, mode="local", seed=17, count=128, steps=1000):
    return av_run.train(folder, seed, count, steps, **SPEC, recipe=mode,
                        data=partial(data, root=root, mode=mode), update=update,
                        sources=[__file__, net.__file__, av_latent.__file__, base.__file__,
                                 table.__file__, transfer.__file__,
                                 Path(table.__file__).with_name("av_table_mix.mjs")])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=MODES, default="local")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--steps", type=int, default=1000)
    print(json.dumps(train(**vars(p.parse_args()))))
