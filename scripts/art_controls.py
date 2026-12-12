"""Post-plan diagnostics on the three authored scores. Never evaluate aesthetic merit."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import art_perception as eyes
from scripts.art_look import load, observe, read, write
from scripts.art_verify import check, difference, extract

SCORES = ("copper", "breath", "passage")
TRIALS = ("inverted", "energy", "picture")
# Second j sees actual video from second j+8. Audio remains bit-identical.
OFFSET = 8


def simple(audio):
    """No visual evidence, named instruments, spectral analysis or cross-fitting."""
    rms = np.sqrt(np.mean(audio.astype(float).reshape(24, -1)**2, axis=1))
    profile = .08 + .32 * (1. - eyes.unit(rms))
    profile[-3] *= .58
    profile[-2:] = 0.
    return np.round(profile, 5)


def order(times):
    """Return a sorted, valid Table observation request and inverse order."""
    shifted = np.remainder(np.asarray(times) + OFFSET, 24.)
    perm = np.argsort(shifted)
    return shifted[perm].tolist(), np.argsort(perm)


def fine(meta, root, times):
    f = read(root/"detail.json")
    check(meta["stamp"] == f["stamp"] and f["times"] == times, "unbound observations")
    check(f["camera"] == dict(meta["frames"]["camera"], width=384, height=240),
          "camera changed")
    check(not f["blank"] and f["frames"] == len(times) == 64, "missing observation")
    return load(root/"detail.rgba", f["hash"], np.uint8, (64,240,384,4))


def gap(line, original):
    return dict(level_mae=float(np.mean(np.abs(line-original))),
                changed_seconds=np.flatnonzero(line != original).tolist())


def apply_controls(parent, slug, serial, root, stage):
    start = perf_counter()
    source = parent/f"{slug}-A{serial}"
    look = parent/f"{slug}-look{serial}"
    meta, audio, frames, d, req = observe(source)
    shifted = np.roll(frames, -OFFSET*8, axis=0)
    perturbed = eyes.describe(audio, shifted)
    p = eyes.request(perturbed)
    times, restore = order(p["times"])
    plan = dict(hash=req["hash"], revision=req["revision"], times=times,
                shifted_selection=p["selected"], offset=OFFSET)
    if stage == "request":
        root.mkdir()
        write(root/"request.json", plan)
        return
    check(read(root/"request.json") == plan, "request mismatch")
    check(read(look/"request.json") == req, "initial request mismatch")
    raw = fine(meta, parent/f"{slug}-look{serial}-fine", req["times"])
    real = eyes.confirm(d,frames,raw)
    rerun = eyes.voice(d,real)
    c = read(look/"C.json")
    check(c["base"] == meta["token"] and c["original"] == meta["digests"],
          "unexpected score")
    check(rerun.tolist() == c["levels"], "critic replay")
    if stage == "plan":
        changed = fine(meta, root/"fine", times)[restore]
        confirms = eyes.confirm(perturbed, shifted, changed)
        t0 = perf_counter()
        energy = simple(audio)
        rms_seconds = perf_counter()-t0
        methods = dict(inverted=eyes.voice(d, real, intent="fracture"), energy=energy,
                       picture=eyes.voice(perturbed, confirms))
        check(methods["inverted"].tolist() == read(look/"critique.json")["opposition"],
              "opposite reading changed")
        # Reports for the following low-resolution probes do not authorize edits.
        swap = eyes.describe(audio[:,::-1], frames)
        wrong_pair = eyes.describe(np.roll(audio, 7*48000, axis=0), frames)
        mask = frames.copy()
        q = req["selected"]["receding"]*8
        mask[q:q+8] = mask[q-1]
        paused = eyes.describe(audio, mask)
        altered = {k: eyes.choose(v) for k,v in
                   (("swapped_stereo",swap),("late_sound",wrong_pair),("paused_view",paused))}
        missing = {}
        for name, operation in (
                ("missing_sound",lambda: eyes.describe(np.zeros_like(audio),frames)),
                ("missing_view",lambda: eyes.describe(audio,np.zeros_like(frames))),
                ("missing_detail",lambda: eyes.confirm(d,frames,raw[:-1])),
                ("stale_detail",lambda: eyes.voice(d,eyes.confirm(d,frames,raw[::-1])))):
            try:
                operation()
            except eyes.InsufficientEvidence:
                missing[name] = "defer"
            else:
                missing[name] = "accepted"
        # Mask all but the visible silhouette. Keep the alpha channel.
        silhouette = np.zeros_like(frames)
        silhouette[..., :3] = (frames[..., 3:] > 0)*200
        silhouette[..., 3] = frames[..., 3]
        try:
            altered["silhouette"] = eyes.choose(eyes.describe(audio,silhouette))
        except eyes.InsufficientEvidence:
            altered["silhouette"] = None
        probes = dict(baseline=req["selected"], shifted_picture=p["selected"],
                      checks=confirms, extra_observations=altered, erasures=missing,
                      replay=True, levels={k: gap(v,rerun) for k,v in methods.items()},
                      all_levels={k:v.tolist() for k,v in methods.items()},
                      energy_measurement_s=rms_seconds, processing_s=perf_counter()-start)
        for label, line in methods.items():
            write(root/(label+".json"),dict(c,levels=line.tolist()))
        write(root/"probes.json",probes)
        print(slug,missing,{k:round(v["level_mae"],4) for k,v in probes["levels"].items()})
        return
    reference = extract(parent/f"{slug}-C{serial}")
    original = extract(source)
    contrasts = {}
    for label in TRIALS:
        row = extract(root/label)
        proposal = read(root/(label+".json"))
        check(row[0]["token"] == meta["token"] and row[0]["source"] == meta["source"],
              "different source")
        check(row[0]["digests"]["lead"] == meta["digests"]["lead"], "lead changed")
        changes = [op for op in row[0]["ops"] if op["op"]=="setParam"]
        check(len(changes) == len(row[0]["ops"]) == 3, "unexpected intervention")
        applied = {(x["node"],x["param"]):x["value"] for x in changes}
        check(list(map(float,applied["marks","values"].split())) == proposal["levels"],
              "control line")
        check(applied["breath","time_s"] == c["rise"] and applied["breath","fall_s"] == c["fall"],
              "timing parameters")
        contrasts[label] = dict(relative_to_C=difference(reference,row),
                                relative_to_A=difference(original,row))
    write(root/"controls.json",contrasts)
    print(slug,[(k, v["relative_to_C"]["audio_max_at"],v["relative_to_C"]["visual_max_at"])
                for k,v in contrasts.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    parser.add_argument("slug",choices=SCORES)
    parser.add_argument("serial",type=int)
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("request","plan","verify"))
    apply_controls(**vars(parser.parse_args()))
