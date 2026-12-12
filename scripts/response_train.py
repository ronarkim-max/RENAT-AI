"""Learn a small response basis using only the Genesis simulations."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from genesis import av_latent, response
from genesis.experience import ExperienceRegistry
from scripts import av_run, response_world as simulations

SPEC = dict(arch=response.ARCH, factory=response.Response, roles=("basis",))


def data(folder, count, *, source):
    x,y,meta = simulations.read(source)
    if count != len(x):
        raise ValueError("unexpected number of simulations")
    # Only a training-loss scale. At test time responses use original units.
    y = (y-y.mean(1,keepdims=True))/np.maximum(y.std(1,keepdims=True),1e-7)
    reg = ExperienceRegistry(folder/"experience.jsonl")
    record = reg.append(dict(
        id="response-world-v1",kind="evidence",origin="simulation",
        family="genesis-response",task="predict response to unseen control coordinates",
        split="train",recipe="support-to-query",
        rights=dict(license="self-generated",consent=True,uses=["analysis","train"]),
        verification=dict(status="passed",checks=["finite","content-and-code","simulation-range"]),
        seeds=[meta["start"],meta["start"]+len(x)],systems=meta["systems"],
        hashes=[meta["x"],meta["y"]]))
    reg.verify()
    manifest = reg.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("ineligible data")
    return (x,y),manifest


def update(model,x,y,seed):
    rng = np.random.default_rng([seed,model.basis.step])
    ids = rng.choice(len(x),24,replace=False)
    n = int(rng.choice([4,8,12]))
    loss,grad = model.loss_grad(x[ids],y[ids],n)
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grad.values()):
        raise ValueError("invalid gradient")
    model.basis.adam_step(grad, lr=.003)
    return (float(loss),)


def train(source,folder,seed=17,steps=1800):
    return av_run.train(folder,seed,simulations.COUNT,steps,**SPEC,recipe="support-to-query",
                        data=partial(data,source=source),update=update,
                        sources=[__file__,response.__file__,simulations.__file__,av_latent.__file__])


def load(folder):
    return av_run.load(folder,**SPEC)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=1800)
    print(json.dumps(train(**vars(p.parse_args()))))
