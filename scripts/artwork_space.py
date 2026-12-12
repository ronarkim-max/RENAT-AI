"""Does a visual intervention reach sound through actual pixels? Development controls only.

Run with a completed artwork_pilot directory and a NEW output directory. No automatic
updates to human projects. Retain the early intervention, the cut and every failed run.
"""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter
import wave

import numpy as np

from genesis import artwork as art
from genesis.util import ContractError, sha256_bytes
from scripts.artwork_material import SCENES, score, return_path
from scripts.artwork_pilot import render, write, gain_edit


def negative_space(rgb):
    """Unlit columns between the first and last lit pixel per row, relative to the whole frame."""
    lit = np.sum(rgb, axis=2) > 3*255*.035
    inside = np.logical_and(np.maximum.accumulate(lit, axis=1),
                            np.maximum.accumulate(lit[:, ::-1], axis=1)[:, ::-1])
    return float((inside & ~lit).mean())


def read_space(directory, receipt):
    start = perf_counter()
    values = np.array([negative_space(rgb) for rgb in art.screen_frames(directory, receipt)])
    if np.ptp(values) < 1e-5:
        raise ContractError("no measurable projected variation")
    return values, round((perf_counter()-start)*1000, 2)


def return_score(values):
    """One frame of history plus the original quarter-second delay. No future normalization."""
    if values.ndim != 1 or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("invalid projected fractions")
    points = np.minimum(1., np.r_[0., values[:-1]]*4)*.047
    return ('opening = steps(values="' + " ".join(f"{v:.7f}" for v in points) + '")\n'
            'tick -> opening.clock\n'
            'afterimage = slew(time_s=0.019, fall_s=0.082)\n'
            'opening.value -> afterimage.in\n'
            'afterimage -> rebound.in\n')


def pcm(directory):
    with wave.open(str(directory/"master.wav"), "rb") as f:
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    return x.reshape(-1, 2).astype(float)/32767.


def contrast(one, two):
    x, y = pcm(one), pcm(two)
    if x.shape != y.shape:
        raise ContractError("different sample dimensions")
    n = np.linalg.norm(x)
    diff = np.linalg.norm(y-x)
    return dict(max_abs=float(np.abs(y-x).max()), different=int(np.count_nonzero(y-x)),
                residual_db=None if not diff or not n else round(float(20*np.log10(diff/n)), 3))


def scene(study, root, i):
    family, offset, _ = SCENES[i]
    base = score(family, offset)
    known = sha256_bytes(base.encode())
    prefix = str(i)+"-"
    def original(k):
        p = study/(prefix+k)
        _, r = art.read_study(p)
        if r["media"]["score"] != known:
            raise ContractError("unexpected original")
        return r
    a, c, d, cut = map(original, ("A", "C", "D", "cut"))
    # These are the two already measured development edits. Never execute supplied Act from the receipt.
    timing = {0: "lag.delay_s = 0.125000000000\n", 3: "lag.delay_s = 0.541666666667\n"}[i]
    change = gain_edit(a["sound"])+timing+return_path(disconnect=True)
    if sha256_bytes(change.encode()) != cut["media"]["edit"]:
        raise ContractError("unexpected reference edit")
    if not (cut["media"]["rgb"] == d["media"]["rgb"] and cut["media"]["wav"] == c["media"]["wav"]):
        raise ContractError("missing counterfactual links")
    vals, cost = read_space(study/(prefix+"cut"), cut)
    moved = "thread.turns = 1.625\n"
    out = {"index": i, "source": cut["media"], "read_ms": cost, "fraction": vals.tolist(), "arms": {}}
    def create(label, suffix):
        _, r = render(root, prefix+label, base, change+suffix)
        if r["base"] != a["base"]:
            raise ContractError("wrong source revision")
        out["arms"][label] = {k: r[k] for k in ("head", "media", "ms", "sound", "screen", "replay")}
        return r
    normal = create("projected", return_score(vals))
    shuffled = create("shuffled", return_score(vals[np.random.default_rng(8801+i).permutation(len(vals))]))
    altered = create("changed", moved)
    fixed = create("fixed", moved+return_score(vals))
    new, cost2 = read_space(root/(prefix+"changed"), altered)
    out.update(changed_fraction=new.tolist(), reobserve_ms=cost2)
    refit = create("reobserved", moved+return_score(new))
    def wav(r):
        return r["media"]["wav"]
    def rgb(r):
        return r["media"]["rgb"]
    out["checks"] = dict(
        baseline_restored=wav(cut) == wav(altered), isolated_visual_intervention=rgb(cut) != rgb(altered),
        retained_image=rgb(normal) == rgb(cut) == rgb(shuffled),
        retained_changed_image=rgb(fixed) == rgb(altered) == rgb(refit),
        audible_path_nonzero=wav(normal) != wav(cut), distinct_from_direct_control=wav(normal) != wav(d),
        sensitivity_to_order=wav(normal) != wav(shuffled), frozen_observation_invariance=wav(normal) == wav(fixed),
        changed_on_reobservation=wav(fixed) != wav(refit))
    out["audio_differences"] = {
        "vs_cut": contrast(study/(prefix+"cut"), root/(prefix+"projected")),
        "vs_D": contrast(study/(prefix+"D"), root/(prefix+"projected")),
        "shuffle": contrast(root/(prefix+"projected"), root/(prefix+"shuffled")),
        "reobserve": contrast(root/(prefix+"fixed"), root/(prefix+"reobserved"))}
    return out


def run(study, root):
    study, root = study.resolve(), root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(scope="development intervention on the same two scores; no artistic ratings", scenes=[], errors={})
    for i in (0, 3):
        try:
            item = scene(study, root, i)
            report["scenes"].append(item)
            print(i, item["checks"], item["audio_differences"], flush=True)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
            report["errors"][i] = type(err).__name__
            print(i, "failed", err, flush=True)
    write(root/"results.json", report)
    if report["errors"] or any(not all(s["checks"].values()) for s in report["scenes"]):
        raise RuntimeError("incomplete or falsified development trial")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.study, args.out)
