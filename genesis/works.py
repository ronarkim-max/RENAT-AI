"""Produce real works from IR (MP4 video+audio, stereo WAV, PLY sculpture, light strips), register them
in the Creative Corpus, record revision history, and build the blind human-evaluation kit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import bench, corpus, tasks, world
from .compile import compile_plan, media_kinds
from .experience import ExperienceRegistry
from .ir import doc_hash

SHOWCASE = ["F02-ecology-sound-light-v0", "F06-ecology-stereo-image-v1", "F10-sync-pulse-space-v1",
            "F11-morphogenesis-image-light-v1", "F13-contagion-drives-sync-v1", "F14-ecology-feeds-pattern-v1"]

# reference-solution failures found while building Bench V2 (scores before → after the fix)
REVISIONS = [
    ("F05-competition-modal-light-v0", 0.6506, "modal strikes too sparse (rate 6/s) for the envelope to follow the share",
     "rate_max 40, decay 0.15 s; demand ramp to 3.0"),
    ("F06-ecology-stereo-image-v0", 0.6183, "ecosystem completed <1 cycle in 6 s: no measurable periodicity",
     "time_scale 4 → 8; particle spawn 40, life 6"),
    ("F08-resonance-image-stereo-v0", 0.6984, "position map −0.5..0.5 left modulation tiny against Poisson noise",
     "map 0..0.5 → full range; particle life 4 frames"),
    ("F13-contagion-drives-sync-v0", 0.6, "epidemic peaked at 0.75 s so coupling fell before sync could grow",
     "SIR time_scale 3.0 → 0.8 (slower spread)"),
    ("F16-wind-drives-resonance-v0", 0.3, "energy map in_hi 20 vs actual max 0.4: media nearly silent",
     "in_hi 0.4"),
]


def _mix(res, kinds, edges):
    """Mix terminal sound outputs once. Preserve the stereo field and use one peak gain."""
    routed = {edge["from"] for edge in edges if edge["to"].endswith(".audio")}
    tracks = [res["outputs"][f"{m}.audio"] for m, kind in kinds.items()
              if kind == "sound" and f"{m}.audio" not in routed]
    if not tracks:
        return None
    n = min(map(len, tracks))
    stereo = any(x.ndim == 2 for x in tracks)
    # Centre mono stems at equal power when the output bus is stereo.
    y = sum(x[:n, None] * (2 ** -0.5) if stereo and x.ndim == 1 else x[:n]
            for x in tracks) / len(tracks)
    return (y / max(1e-9, np.abs(y).max()) * 0.9).astype(np.float32)


def render_plan(plan, case, out: Path, *, probe_timing: bool = False) -> dict:
    doc = compile_plan(plan, work_id=case["id"], intent=case["brief"], seed=case["seed"], duration_s=case["duration_s"])
    res = world.execute(doc)
    arts = world.render_artifacts(res, doc, out)
    kinds = media_kinds(plan)
    frames = next((res["outputs"][f"{m}.frames"] for m, k in kinds.items() if k == "image"), None)
    audio = _mix(res, kinds, doc["edges"])
    if frames is not None:
        h = world.render_mp4(frames, audio, int(doc["world"]["clock"]["frame_rate"]), int(doc["world"]["clock"]["sample_rate"]),
                             out / "work.mp4")
        if h:
            arts["work.mp4"] = h
    result = {"doc": doc, "artifacts": arts}
    if probe_timing and frames is not None and audio is not None:
        from .av_timing import observe
        clock = doc["world"]["clock"]
        result["av_timing"] = observe(frames, audio, clock["frame_rate"], clock["sample_rate"])
    return result


def produce(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = ExperienceRegistry(out_dir / "corpus.jsonl")
    for s in corpus.SEED_SOURCES:
        corpus.add_source(reg, s)
    cases, refs, _ = bench.load_v2()
    by = {c["id"]: c for c in cases}
    works = {}
    for cid in SHOWCASE:
        c = by[cid]
        r = render_plan(refs[cid], c, out_dir / "works" / cid)
        g = bench.grade(c, refs[cid])
        corpus.add_creation(reg, f"work-{cid}", plan=refs[cid], ir_hash=doc_hash(r["doc"]), artifacts=r["artifacts"],
                            grade=g, author="agent:claude-genesis", brief=c["brief"], family=c["family"])
        works[cid] = {"score": g["score"], "artifacts": sorted(r["artifacts"])}
    for cid, before, failure, fix in REVISIONS:
        after = bench.grade(by[cid], refs[cid])["score"]
        corpus.add_revision(reg, f"rev-{cid}", parent=f"ref-{cid}", failure=failure, fix=fix,
                            before={"score": before}, after={"score": after}, family=by[cid]["family"])
    # RAI-R001 A/B/C as audiovisual pieces for the blind kit
    rai = {}
    for cond in "ABC":
        doc = tasks.build_rai(cond, "video_ramp")
        res = world.execute(doc)
        d = out_dir / "rai" / cond
        d.mkdir(parents=True, exist_ok=True)
        h = world.render_mp4(res["outputs"]["video.frames"], res["outputs"]["audio.audio"], 24, 22050, d / "rai.mp4")
        rai[cond] = d / "rai.mp4"
        corpus.add_creation(reg, f"work-rai-r001-{cond}", plan={"condition": cond}, ir_hash=doc_hash(doc),
                            artifacts={"rai.mp4": h}, grade=None, author="agent:claude-genesis",
                            brief=doc["intent"]["text"], family="rai-r001")
    kit = corpus.blind_kit(rai, out_dir / "blind-kit-rai-r001", seed=7)
    reg.append({"id": "blindkit-rai-r001", "kind": "evidence", "origin": "simulation", "task": "blind pairwise kit RAI-R001 A/B/C",
                "family": "heval-rai-r001", "split": "dev", "kit": kit,
                "rights": {"license": "self-generated", "consent": True, "uses": ["reference", "analysis"]},
                "verification": {"status": "unverified", "by": "awaiting-human-raters"}})
    return {"works": works, "blind_kit": kit, "corpus": corpus.corpus_stats(reg), "chain_records": reg.verify()}


if __name__ == "__main__":
    import sys
    print(json.dumps(produce(Path(sys.argv[1])), indent=1, ensure_ascii=False, default=str))
