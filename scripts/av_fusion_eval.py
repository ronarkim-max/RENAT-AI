"""Paired development test of extra training examples and frequency fusion."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_fusion as net, av_separate as base
from scripts import av_fusion_train as train, av_wave_eval as dev, av_stems as scenes

RECIPES = ("plain-modal", *train.RECIPES)
INITS = (17, 47, 97)
START = 320000


def load(root):
    models, runs = {}, {}
    for recipe in RECIPES:
        for init in INITS:
            name = f"{recipe}-{init}"
            folder = root/name
            fn = train.load if recipe.startswith("fusion") else train.base.load
            model, seed = fn(folder)
            r = json.loads((folder/"run.json").read_bytes())
            expected = "ordered-mask" if recipe == "plain-modal" else recipe
            if seed != init or r["meta"]["recipe"] != expected or r["count"] != 128 or r["steps"] != 500:
                raise ValueError("unpaired training conditions")
            models[name], runs[name] = model, r
    return models, runs


def one(seed, kind, models, *, codec=False):
    if seed < START:
        raise ValueError("new development seeds only")
    panels, mix, refs = scenes.scene(seed, kind)
    if codec:
        with TemporaryDirectory() as tmp:
            panels, mix = dev.decode(panels, mix, Path(tmp)/"readback.mp4")
    return measure(seed, panels, mix, refs, models)


def measure(seed, panels, mix, refs, models, *, sr=scenes.SR, fps=scenes.FPS, extra=False):
    spec = base.stft(mix)
    x = base.visual(panels, len(mix), sr=sr, fps=fps)
    a = net.envelopes(spec)
    data = {"mix": dev.scores(np.stack([mix, mix]), refs).round(7).tolist()}
    residual = 0.
    gains = {}

    def score(name, mask):
        nonlocal residual
        y = base.reconstruct(mix, spec, mask)
        residual = max(residual, float(abs(y.sum(0)-mix).max()))
        data[name] = dev.scores(y, refs).round(7).tolist()

    score("motion", dev.prior(x, spec, "motion"))
    score("tuned", dev.direct(x, a[:, :-1], "brightness", 1, 12, .75))
    if extra:
        score("brightness", dev.prior(x, spec, "brightness"))
        score("correlation", dev.direct(x, a[:, :-1]))
        score("reference", dev.reference_mask(refs))
    energy = (np.abs(spec)**2).sum(0)
    for name, model in models.items():
        fused = name.startswith("fusion")
        sound = a if fused else a[:, :-1]
        score(name, model.forward(x[None], sound[None])[0])
        if name.startswith("fusion-balanced"):
            init = name.split("-")[-1]
            score("disabled-"+init, model.forward(x[None], sound[None], fixed=True)[0])
            weights = model.forward(x[None], sound[None], gains=True)[0]
            gains[init] = np.average(weights, axis=0, weights=energy).round(6).tolist()
    return dict(seed=seed, residual=residual, gains=gains, metrics=data)


def summarize(rows):
    m = {key: np.asarray([r["metrics"][key] for r in rows]) for key in rows[0]["metrics"]}
    delta = {key: (v[:, 0]-m["mix"][:, 0]).mean(1) for key, v in m.items()}
    out = {}
    more = [k for k in ("brightness", "correlation", "reference") if k in m]
    for key in ("tuned", "motion", *more, *RECIPES, "disabled"):
        keys = [key] if key in m else [f"{key}-{i}" for i in INITS]
        # Average initializations within a scene. They are not independent works.
        delta[key] = np.mean([delta[k] for k in keys], axis=0)
        out[key] = dict(improvement=dev.paired(delta[key]),
                        snr=round(float(np.mean([m[k][:, 1] for k in keys])), 4),
                        by_init=[dev.paired(delta[k]) for k in keys])
    pairs = {"data_on_plain": ("plain-balanced", "plain-modal"),
             "data_on_fusion": ("fusion-balanced", "fusion-modal"),
             "gate_on_modal": ("fusion-modal", "plain-modal"),
             "gate_on_balanced": ("fusion-balanced", "plain-balanced"),
             "active_vs_disabled": ("fusion-balanced", "disabled"),
             "vs_motion": ("fusion-balanced", "motion"),
             "vs_tuned": ("fusion-balanced", "tuned")}
    weights = np.asarray([list(r["gains"].values()) for r in rows])
    return dict(n=len(rows), methods=out,
                gains=weights.mean((0, 1)).round(5).tolist(),
                pairs={key: dev.paired(delta[a]-delta[b]) for key, (a,b) in pairs.items()},
                max_residual=max(r["residual"] for r in rows))


def run(root, out, start=START, count=128, other=64, codec=32):
    if start < START or not 1 <= count <= 2000 or not 0 <= other <= 2000 or not 0 <= codec <= 2000:
        raise ValueError("invalid development range")
    models, runs = load(root)
    out.mkdir(exist_ok=False, parents=True)
    result = dict(runs=runs, cases={})
    result["profile"] = {name: dev.profile(models[name], {"best": ("brightness", 1, 12, .75)})
                         for name in ("plain-balanced-17", "fusion-balanced-17")}
    with (out/"fusion-observations.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for i, kind in enumerate((*scenes.KINDS, "mp4")):
            n = codec if kind == "mp4" else count if kind in ("modal", "unison") else other
            if not n:
                continue
            rows = []
            for seed in range(start+2000*i, start+2000*i+n):
                r = one(seed, "modal" if kind == "mp4" else kind, models, codec=kind=="mp4")
                rows.append(r)
                f.write(json.dumps(dict(kind=kind, **r), allow_nan=False, separators=(",", ":"))+"\n")
            f.flush()
            result["cases"][kind] = summary = summarize(rows)
            print(kind, n, {k: v["improvement"]["mean"] for k,v in summary["methods"].items()},
                  summary["gains"], flush=True)
    raw = json.dumps(result, indent=2, allow_nan=False)+"\n"
    (out/"fusion-results.json").write_text(raw, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=START)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--other", type=int, default=64)
    p.add_argument("--codec", type=int, default=32)
    run(**vars(p.parse_args()))
