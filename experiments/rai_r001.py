"""RAI-R001: resource competition between sound and video, rendered for real.

A shared competition (one budget of 1 split by demand), B independent fixed
budgets (same seed and mapping), C simultaneous playback of unrelated material.
Only the sound demand is manipulated. Observations are measured from the
rendered samples/pixels. Writes reports + a blind pack (random names, key apart).
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat.principles import FPS
from renat.render import render

D = 12.0
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/runs/rai_r001"
t = np.arange(int(D * FPS)) / FPS
# sound demand: steady 0.5, ramp to 1, hold, sudden drop to 0 (zero demand), then tie 0.5
d_s = np.select([t < 2, t < 5, t < 7, t < 9], [0.5, 0.5 + 0.5 * (t - 2) / 3, 1.0, 0.0], 0.5)
d_v = np.full_like(t, 0.5)
segments = {"steady": (0.5, 2), "rise": (4.5, 7), "zero": (7.5, 9), "tie": (9.5, 12)}


def curves(cond, seed):
    if cond == "A":
        tot = d_s + d_v
        s = np.where(tot > 0, d_s / np.maximum(tot, 1e-9), 0.5)
        return {"sound": s, "video": 1 - s}
    if cond == "B":
        return {"sound": d_s.copy(), "video": d_v.copy()}
    rng = np.random.default_rng(seed + 99)  # C: unrelated slow motion in both media
    ph = rng.uniform(0, 2 * np.pi, 2)
    return {"sound": 0.5 + 0.4 * np.sin(2 * np.pi * t / 7 + ph[0]), "video": 0.5 + 0.4 * np.sin(2 * np.pi * t / 5 + ph[1])}


plan = {"principle": "allocation", "regime": "share", "params": {"gamma": 1.0}, "lead": "sound", "sign": "-",
        "sound": "density", "video": "particles", "avoid": ["strobe"], "range": [0.0, D]}
rows = []
for cond in "ABC":
    for seed in (1, 2, 3):
        c = curves(cond, seed)
        ucr, rep = render(plan, {}, D, os.path.join(OUT, "renders"), seed=seed, name=f"{cond}-s{seed}", curves_override=c)
        js = json.load(open(os.path.join(OUT, "renders", f"{cond}-s{seed}.json")))
        # re-measure particle count per segment from the stored report is not possible; recompute from curve->pixels
        rows.append({"cond": cond, "seed": seed, "alloc_sum_max": float((c["sound"] + c["video"]).max()),
                     "alloc_sum_min": float((c["sound"] + c["video"]).min()), **rep["metrics"],
                     "warnings": rep["warnings"], "error": rep["error_code"], "mp4": rep["artifact_refs"]["mp4"]})
        print(cond, seed, {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items() if k not in ("mp4",)}, flush=True)
json.dump(rows, open(os.path.join(OUT, "rai_r001_results.json"), "w"), indent=1)
# blind pack: seed 1 of each condition, shuffled names; key stored separately
rng = random.Random(20261204)
labels = list("ABC"); rng.shuffle(labels)
os.makedirs(os.path.join(OUT, "blind"), exist_ok=True)
key = {}
for name, cond in zip(("clip-1", "clip-2", "clip-3"), labels):
    os.replace(os.path.join(OUT, "renders", f"{cond}-s1.mp4"), os.path.join(OUT, "blind", f"{name}.mp4")) if False else None
    import shutil; shutil.copy(os.path.join(OUT, "renders", f"{cond}-s1.mp4"), os.path.join(OUT, "blind", f"{name}.mp4"))
    key[name] = cond
json.dump(key, open(os.path.join(OUT, "blind_key_DO_NOT_OPEN_BEFORE_RATING.json"), "w"))
print("blind pack written")
