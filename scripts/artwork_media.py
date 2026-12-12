"""Offline development comparisons for two native studies. No submissions or model updates.

The source directories are untouched. Use only the generated studies, never personal material.
The key and the unblinded receipts are outside for_raters/. Use a new seed for each rater.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import subprocess
from time import perf_counter

import numpy as np

from genesis import artwork as art
from genesis.corpus import blind_kit
from genesis.experience import ExperienceRegistry
from genesis.util import ContractError, sha256_file
from scripts.artwork_pilot import write

CRITERIA = ("craft", "form", "material", "time", "concept", "originality", "finish", "preference")
TARGET = -18.
FF = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-filter_threads", "1",
      "-filter_complex_threads", "1", "-threads", "1"]


def launch(args):
    return subprocess.run([str(x) for x in args], check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=360)


def loudness(path):
    text = launch(FF+["-i", path, "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.decode("utf8", "replace")
    values = re.findall(r"\bI:\s*(-?[\d.]+)\s+LUFS", text)
    peaks = re.findall(r"Peak:\s*(-?[\d.]+)\s+dBFS", text)
    if not values or not peaks:
        raise ContractError("no independent level measurement")
    return {"lufs": float(values[-1]), "true_peak": float(peaks[-1])}


def check_movie(path, s, sound, model):
    data = json.loads(launch(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]).stdout)
    v, a = data["streams"]
    n, fps = s["frames"], s["fps"]
    if not (v["codec_name"] == "h264" and int(v["nb_frames"]) == n and v["avg_frame_rate"] == f"{fps}/1"
            and v["width"] == s["width"] and v["height"] == s["height"]
            and a["codec_name"] == "aac" and int(a["sample_rate"]) == sound["sr"] and a["channels"] == 2
            and all(abs(float(t["start_time"])) < .0001 and abs(float(t["duration"])-n/fps) < .002 for t in (a,v))):
        raise ContractError("invalid presentation clocks")
    level = loudness(path)
    if abs(level["lufs"]-TARGET) > .3 or level["true_peak"] > -1.:
        raise ContractError(f"check presentation level {level}")
    # Decode the actual delivery file. Cropping the final audio codec padding is explicit.
    args = FF+["-v", "error", "-i", path, "-threads", "1"]
    raw = launch(args+["-an", "-vf", "scale=160:160:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout
    video = np.frombuffer(raw, np.uint8).reshape(n, 160, 160, 3)
    samples = np.frombuffer(launch(args+["-vn", "-f", "f32le", "-"]).stdout, "<f4").reshape(-1, 2)
    expected = n*sound["sr"]//fps
    if not expected <= len(samples) < expected+1024:
        raise ContractError("unexpected audio length")
    post = art.Trace(art.listen(samples[:expected], n), art.watch(video))
    return dict(frames=n, width=v["width"], height=v["height"], fps=fps, audio_samples=expected,
                codec_padding=len(samples)-expected, sha256=sha256_file(path), level=level,
                timing=art.infer(post, model)["lag"])


def encode(directory, out, model, original):
    started = perf_counter()
    trace, r = art.read_study(directory)
    if (r["base"] != original["base"] or r["head"] != original["head"] or
            any(r["media"][k] != original["media"][k] for k in ("score", "edit", "wav"))):
        raise ContractError("not a second render of this score")
    s, sound = r["screen"], r["sound"]
    if s["width"] != s["height"] or s["fps"] != original["screen"]["fps"]:
        raise ContractError("incompatible screen")
    before = loudness(directory/"master.wav")
    gain = TARGET - before["lufs"]
    if before["true_peak"]+gain > -1.:
        raise ContractError("cannot match the comparison level with a constant gain")
    launch(FF+["-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f'{s["width"]}x{s["height"]}', "-framerate", s["fps"],
               "-i", directory/"screen.rgb", "-threads", "1", "-i", directory/"master.wav",
               "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
               "-af", f"volume={gain:.6f}dB", "-c:v", "libx264", "-threads:v", 1,
               "-crf", 15, "-preset", "fast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-threads:a", 1, "-b:a", "256k", "-movflags", "+faststart", out])
    for k, name in (("wav", "master.wav"), ("rgb", "screen.rgb")):
        if sha256_file(directory/name) != r["media"][k]:
            raise ContractError("source changed during encoding")
    result = check_movie(out, s, sound, model)
    result.update(pre_timing=art.infer(trace, model)["lag"], source_media=r["media"],
                  master_level=before, gain_db=round(gain, 3), seconds=round(perf_counter()-started, 3))
    if result["pre_timing"] != result["timing"]:
        raise ContractError("delivery changed or obscured timing evidence")
    return result


def run(study, edition, output):
    output.mkdir(parents=True, exist_ok=False)
    if not (study/"experience.jsonl").is_file():
        raise ContractError("missing study")
    model, evidence = art.train(ExperienceRegistry(study/"experience.jsonl"))
    reference = json.loads((study/"results.json").read_bytes())
    if evidence["sha256"] != reference["models"][0]["sha256"]:
        raise ContractError("different calibration")
    report = dict(criterion_order=list(CRITERIA), target_lufs=TARGET, presentations={}, kits=[])
    for label, idx in (("I", 0), ("II", 3)):
        items = {}
        for arm in "ABCD":
            name = f"{idx}-{arm}"
            original = reference["scenes"][idx]["arms"][arm]
            movie = output/(name+".mp4")
            result = encode(edition/name, movie, model, original)
            print(name, result["level"], result["pre_timing"], result["timing"], result["seconds"], flush=True)
            report["presentations"][name] = result
            write(output/(name+".json"), result)
            items[arm] = movie
        these = [report["presentations"][f"{idx}-{arm}"] for arm in "ABCD"]
        if (max(v["level"]["lufs"] for v in these)-min(v["level"]["lufs"] for v in these) > .3
                or len({(v["width"], v["height"], v["frames"], v["fps"]) for v in these}) != 1
                or these[0]["source_media"]["rgb"] != these[1]["source_media"]["rgb"]):
            raise ContractError("non-equivalent presentation")
        kit = blind_kit(items, output/label, seed=secrets.randbits(128), criteria=CRITERIA, allow_abstain=True,
                        balanced_order=True)
        report["kits"].append(kit)
    write(output/"measurements.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("edition", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.study, args.edition, args.output)
