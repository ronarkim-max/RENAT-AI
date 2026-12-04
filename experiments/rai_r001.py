"""RAI-R001 as UCR 0.2 works: resource competition between sound and video.

A shared competition (one budget of 1 split by demand), B independent fixed
budgets (same seed and mapping), C simultaneous playback of unrelated motion.
Only the sound demand is manipulated. Observations are measured from the
rendered samples/pixels. Also writes a blind pack (random names, key apart).
"""
import json, os, random, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat import ucr as U
from renat.render import corr, render_work

D = 12.0
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/runs/rai_r001"
EPS = 1e-3
# sound demand: steady 0.5, ramp to 1 (2-5 s), hold, sudden drop to 0 at 7 s, tie 0.5 from 9 s
DEMAND = [(0, 0.5), (2, 0.5), (5, 1.0), (7, 1.0), (7 + EPS, 0.0), (9, 0.0), (9 + EPS, 0.5), (D, 0.5)]


def curve(nid, pts):
    ps = []
    for i, (t, v) in enumerate(pts):
        ps += [U.param(f"t{i}", t, 0, D), U.param(f"v{i}", v, 0, 1)]
    return U.node(nid, "source", "curve", [U.port("out", "out")], ps)


def lfo(nid, period, phase):
    return U.node(nid, "source", "lfo", [U.port("out", "out")],
                  [U.param("center", 0.5, 0, 1), U.param("depth", 0.4, 0, 1), U.param("period", period, 0.1, 60), U.param("phase", phase, -7, 7)])


def work(cond, seed):
    snd = U.node("sound", "audio", "sound", [U.port("density", "in")], [])
    pic = U.node("picture", "visual", "picture", [U.port("particles", "in")], [])
    if cond == "A":
        al = U.node("alloc", "mapper", "alloc", [U.port("demand_a", "in"), U.port("demand_b", "in"), U.port("a", "out"), U.port("b", "out")],
                    [U.param("gamma", 1.0, 0.1, 12)])
        nm = [curve("demand_sound", DEMAND), curve("demand_video", [(0, 0.5), (D, 0.5)]), al, snd, pic]
        es = [U.edge("e1", "demand_sound", "out", "alloc", "demand_a"), U.edge("e2", "demand_video", "out", "alloc", "demand_b"),
              U.edge("e3", "alloc", "a", "sound", "density"), U.edge("e4", "alloc", "b", "picture", "particles")]
    elif cond == "B":
        nm = [curve("demand_sound", DEMAND), curve("demand_video", [(0, 0.5), (D, 0.5)]), snd, pic]
        es = [U.edge("e1", "demand_sound", "out", "sound", "density"), U.edge("e2", "demand_video", "out", "picture", "particles")]
    else:
        ph = np.random.default_rng(seed + 99).uniform(0, 2 * np.pi, 2)
        nm = [lfo("motion_sound", 7, ph[0]), lfo("motion_video", 5, ph[1]), snd, pic]
        es = [U.edge("e1", "motion_sound", "out", "sound", "density"), U.edge("e2", "motion_video", "out", "picture", "particles")]
    intent = {"original": "조용해지는 게 아니라, 한쪽이 힘을 얻어서 다른 쪽이 자리를 뺏기는 느낌", "must": ["allocation:share"],
              "must_not": ["strobe"], "options": [], "protected_ranges": []}
    return U.new_work(f"RAI-R001-{cond}", nm, es, D, intent=intent, seed=seed, work_id=f"rai-r001-{cond.lower()}")


rows = []
for cond in "ABC":
    for seed in (1, 2, 3):
        doc = work(cond, seed)
        res, obs, rep = render_work(doc, os.path.join(OUT, "renders"), name=f"{cond}-s{seed}")
        s = res["signals"]
        tot = s["sound.density"] + s["picture.particles"]
        a, v = obs["audio"]["density"], obs["picture"]["particles"]
        rows.append({"cond": cond, "seed": seed, "alloc_sum_min": float(tot.min()), "alloc_sum_max": float(tot.max()),
                     "corr_sound_to_video_lag1": corr(a, v, 1), **rep["metrics"], "warnings": rep["warnings"],
                     "error": rep["error_code"], "ucr_hash": rep["ucr_hash"], "mp4": rep["artifact_refs"]["mp4"]})
        print(cond, seed, round(rows[-1]["corr_sound_to_video_lag1"], 3), round(tot.min(), 3), round(tot.max(), 3), flush=True)
json.dump(rows, open(os.path.join(OUT, "rai_r001_results.json"), "w"), indent=1)
rng = random.Random(20261204)
labels = list("ABC"); rng.shuffle(labels)
os.makedirs(os.path.join(OUT, "blind"), exist_ok=True)
key = {}
for name, cond in zip(("clip-1", "clip-2", "clip-3"), labels):
    shutil.copy(os.path.join(OUT, "renders", f"{cond}-s1.mp4"), os.path.join(OUT, "blind", f"{name}.mp4"))
    key[name] = cond
json.dump(key, open(os.path.join(OUT, "blind_key_DO_NOT_OPEN_BEFORE_RATING.json"), "w"))
