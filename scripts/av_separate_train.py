"""Train a pixel-conditioned separation mask on isolated Genesis renders only."""
import argparse
import json
from pathlib import Path

import numpy as np

from genesis import av_latent, av_separate as net, compile, laws, world
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes
from scripts import av_run, av_stems as scenes

SPEC = dict(arch=net.ARCH, factory=net.Separator, roles=("visual",))
BINS = 48


def load(folder):
    return av_run.load(folder, **SPEC)


def example(seed, kind="modal", sound_fn=None):
    pixels, mix, stems = scenes.scene(seed, kind)
    if not np.array_equal(stems.sum(0), mix):
        raise ValueError("bad mixture")
    spec = net.stft(mix)
    # Train on the highest energy mixture bins, then predict all bins.
    bins = np.argsort((np.abs(spec)**2).sum(0), kind="stable")[-BINS:]
    x = net.visual(pixels, len(mix))
    a = net.sound(spec[:, bins]) if sound_fn is None else sound_fn(spec, bins)
    power = np.stack([np.abs(net.stft(s)[:, bins])**2 for s in stems])
    return x, a, power/power.sum()


def data(folder, count, *, sample=example, recipe="ordered-mask", family="synthetic-modal-particles-v1"):
    if not 8 <= count <= scenes.LIMIT-scenes.START:
        raise ValueError("invalid training range")
    for i in range(count):
        item = sample(scenes.START+i)
        if i == 0:
            arrays = [np.empty((count, *z.shape)) for z in item]
        for arr, z in zip(arrays, item):
            if not np.isfinite(z).all():
                raise ValueError("invalid evidence")
            arr[i] = z
    registry = ExperienceRegistry(folder/"experience.jsonl")
    record = registry.append(dict(
        id=f"av-separate-{scenes.START}-{count}", kind="evidence", origin="simulation",
        task="estimate two ordered waveforms conditioned on two panels",
        family=family, recipe=recipe, split="train",
        rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["finite", "mixture-equality", "train-range"]),
        seeds=[scenes.START, scenes.START+count], hashes=[sha256_bytes(z.tobytes()) for z in arrays]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("ineligible data")
    return arrays, manifest


def update(model, pixels, audio, power, seed):
    rng = np.random.default_rng([seed, model.visual.step])
    ids = rng.choice(len(audio), 8, replace=False)
    loss, grad = model.forward(pixels[ids], audio[ids], power[ids])
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grad.values()):
        raise ValueError("invalid gradient")
    model.visual.adam_step(grad, lr=.005)
    return (float(loss),)


def train(folder, seed=17, count=128, steps=500):
    return av_run.train(folder, seed, count, steps, **SPEC, recipe="ordered-mask",
                        data=data, update=update, sources=[__file__, net.__file__,
                        av_latent.__file__, scenes.__file__, world.__file__,
                        compile.__file__, laws.__file__])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--steps", type=int, default=500)
    print(json.dumps(train(**vars(p.parse_args()))))
