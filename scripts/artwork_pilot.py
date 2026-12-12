"""Reproducible, local artwork study. Run as python -m scripts.artwork_pilot NEW_DIRECTORY.

Never edits an existing project, uses a standing model, or submits any judgment as a vote.
Requires RENAT_TABLE_DIR pointing at the Table checkout with scripts/render-study.ts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from genesis import artwork as art
from genesis.experience import ExperienceRegistry
from genesis.util import sha256_bytes, sha256_file
from scripts.artwork_material import FPS, REST, MOTIFS, SCENES, score, return_path

SEEDS = (17, 47, 97)


def write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def render(root, name, source, edit=None, size=160):
    runner = Path(os.environ["RENAT_TABLE_DIR"]).resolve()/"scripts/render-study.ts"
    if not runner.is_file():
        raise ValueError("Table renderer missing")
    directory = root/name
    score_file = root/(name+".act")
    with score_file.open("x", encoding="utf8", newline="\n") as f:
        f.write(source)
    delta = "-"
    if edit:
        delta = root/(name+".edit.act")
        with delta.open("x", encoding="utf8", newline="\n") as f:
            f.write(edit)
    env = dict(os.environ, RENAT_TABLE_LIBRARY=str(root/"library"), RAYON_NUM_THREADS="1")
    with (root/(name+".log")).open("xb") as f:
        subprocess.run(["node", str(runner), str(directory), str(score_file), str(delta), "eye", str(size), str(size)],
                       cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=360)
    trace, receipt = art.read_study(directory)
    if (receipt["media"]["score"] != sha256_bytes(source.encode()) or
            receipt["media"]["edit"] != (sha256_bytes(edit.encode()) if edit else None)):
        raise art.ContractError("rendered a different candidate")
    print(name, receipt["ms"]["total"], receipt["sound"]["integrated_lufs"], receipt["sound"]["batchPeakError"], flush=True)
    return trace, receipt


def gain_edit(sound):
    # All source scores have one named output at 0.6. Never alter someone else's gain.
    if sound["integrated_lufs"] is None or sound["true_peak_dbtp"] is None:
        raise ValueError("no level reference")
    db = min(-16-sound["integrated_lufs"], -1-sound["true_peak_dbtp"])
    return f"house.gain = {min(4, .6 * 10**(db/20)):.9f}\n" if abs(db) >= .01 else ""


def external_check(trace, events, intended):
    """Independent, order-preserving event checks. Use the score only after a decision.

    Loud attacks and expansion are located separately in one-frame neighborhoods
    of prespecified events. Report missed events rather than assigning a nearest
    peak to every slot. No network output, no cosine or estimated lag enters here.
    """
    level = trace.audio[:, 0]
    area = trace.visual[:, 0]
    sound_events = np.flatnonzero(np.diff(level, prepend=level[0]) > .18 * np.ptp(level))
    light_events = np.flatnonzero(np.diff(area, prepend=area[0]) > .18 * np.ptp(area))
    pairs = []
    for t, _ in events:
        sound = sound_events[abs(sound_events-t) <= 1]
        light = light_events[abs(light_events-t-intended) <= 1]
        if len(sound) and len(light):
            pairs.append([int(t), int(sound[0]), int(light[0])])
    return dict(total=len(events), paired=len(pairs), anchors=pairs,
                sound_edges=sound_events.tolist(), picture_edges=light_events.tolist())


def controls(trace, net, goal, seed):
    rng = np.random.default_rng(seed)
    silent = art.Trace(trace.audio*0, trace.visual)
    still = art.Trace(trace.audio, np.repeat(trace.visual[:1], len(trace.audio), axis=0))
    scrambled = art.Trace(trace.audio, trace.visual[rng.permutation(len(trace.audio))])
    measured = art.infer(trace, net)
    return dict(silent=art.infer(silent, net), still=art.infer(still, net),
                scrambled=art.infer(scrambled, net), no_intent=art.critique(measured, None),
                opposite_intent=art.critique(measured, 3 if goal == 0 else 0))


def evidence(receipt):
    keys = ("head", "base", "media", "sound", "screen", "ms", "replay")
    return {k: receipt[k] for k in keys} | {"change": receipt["change"]}


def validate_comparisons(receipts):
    """Checks on the finished media, separate from the timing learner."""
    a, b, c, d, cut = (receipts[k] for k in ("A", "B", "C", "D", "cut"))
    if any(r["base"] != a["base"] for r in receipts.values()):
        raise ValueError("candidates did not start at the same work")
    return dict(level_only_preserved_pixels=a["media"]["rgb"] == b["media"]["rgb"],
                timing_preserved_audio=b["media"]["wav"] == c["media"]["wav"],
                shape_changed_pixels=c["media"]["rgb"] != d["media"]["rgb"],
                disconnect_preserved_pixels=d["media"]["rgb"] == cut["media"]["rgb"],
                disconnect_changed_sound=d["media"]["wav"] != cut["media"]["wav"],
                disconnect_restored_sound=c["media"]["wav"] == cut["media"]["wav"])


def run(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    registry = ExperienceRegistry(root/"experience.jsonl")
    report = {"scope": "development only. No preference, professional or originality ratings.", "scenes": []}
    reference = score("reference", 0)
    _, rr = render(root, "calibration", reference)
    report["calibration"] = evidence(rr)
    art.record_calibration(registry, root/"calibration", "reference",
                           expected_score=sha256_bytes(reference.encode()),
                           rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]))
    models = [art.train(registry, s) for s in SEEDS]
    net = models[0][0]
    report["models"] = [m for _, m in models]
    initial = art.model(SEEDS[0])
    report["calibration_seconds"] = round(perf_counter()-started, 4)
    for i, (family, shift, goal) in enumerate(SCENES):
        scene = {"index": i, "family": family, "target_frames": goal, "source_lag": shift, "arms": {}, "errors": {}}
        report["scenes"].append(scene)
        prefix = str(i)+"-"
        source = score(family, shift)
        try:
            a, receipt = render(root, prefix+"A", source)
            before = perf_counter()
            measured = art.infer(a, net)
            critique = art.critique(measured, goal)
            timing = art.delay_edit(critique, current=REST/FPS, fps=FPS, maximum=1)
            level = gain_edit(receipt["sound"])
            scene.update(decision_ms=round(1000*(perf_counter()-before), 4),
                         timing=measured, critique=critique, initial=art.infer(a, initial),
                         trained=[art.infer(a, n) for n, _ in models], controls=controls(a, net, goal, 911+i))
            versions = {"A": (a, receipt)}
            # One candidate per arm. A repeated edit reuses the exact same score in a fresh project.
            variants = {"B": level, "C": level+timing, "D": level+timing+return_path(),
                        "cut": level+timing+return_path(disconnect=True)}
            for arm, edit in variants.items():
                try:
                    versions[arm] = render(root, prefix+arm, source, edit)
                except (subprocess.SubprocessError, ValueError, OSError, art.ContractError) as e:
                    scene["errors"][arm] = type(e).__name__
                    print(prefix+arm, "FAILED", type(e).__name__, flush=True)
            for arm, (trace, rec) in versions.items():
                item = evidence(rec)
                item["sensed"] = art.infer(trace, net)
                item["events"] = external_check(trace, MOTIFS[family][1], goal)
                scene["arms"][arm] = item
            if not scene["errors"]:
                scene["checks"] = validate_comparisons({k: v[1] for k, v in versions.items()})
            # A successful replay is not a verified improvement. Revisions are explicitly dev/analysis only.
            for key, item in scene["arms"].items():
                registry.append(dict(id=prefix+key, kind="revision", origin="simulation", family=family,
                    split="dev", task="development audiovisual timing", media=item["media"], revision=item["head"]["hash"],
                    base=item["base"]["hash"], change=item["change"], intent=goal, proposal=critique if key in ("C","D","cut") else None,
                    observation=item["sensed"], events=item["events"], ms=item["ms"], artistic_quality=None,
                    rights=dict(license="self-generated", consent=True, uses=["analysis"]),
                    verification=dict(status="passed", checks=["binding", "media", "reopened-wav"])))
        except (subprocess.SubprocessError, ValueError, OSError, art.ContractError) as e:
            scene["errors"]["scene"] = type(e).__name__
            print(i, "FAILED", type(e).__name__, flush=True)
        write(root/("scene-"+str(i)+".json"), scene)
    report.update(entries=registry.verify(), manifest=registry.training_manifest(), families=registry.leak_audit(),
                  seconds=round(perf_counter()-started, 4))
    if (report["manifest"]["records"] != report["models"][0]["inputs"] or
            art.train(registry, SEEDS[0])[1]["sha256"] != net.param_hash()):
        raise art.ContractError("model or training input changed after evaluation")
    report["registry_file"] = sha256_file(root/"experience.jsonl")
    write(root/"results.json", report)
    if any(s["errors"] for s in report["scenes"]):
        raise RuntimeError("incomplete study, see results and local logs")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
