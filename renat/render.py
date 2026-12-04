"""Offline renderer for UCR 0.2 works: 48 kHz sound, 30 fps picture, virtual lights.

The runtime (renat.runtime) computes every signal; this module only turns the
inputs of `sound`, `picture` and `light` nodes into samples and pixels, then
measures the rendered result again (samples/pixels, not the plan), so a
report can disagree with the plan.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import wave

import numpy as np

from . import ucr as U
from .runtime import run

SR = 48_000
W, H = 480, 270


# ------------------------------------------------------------ plan -> UCR
def plan_work(plan: dict, cond: dict, duration: float, seed: int = 1, name="plan"):
    """A RENAT plan (bench JSON) as a UCR work: principle -> lead medium -> 1-frame delay -> follower."""
    from .principles import ALL_CARDS
    pid = plan["principle"]
    card = ALL_CARDS[pid]
    follow = "video" if plan["lead"] == "sound" else "sound"
    pr_params = [U.param(k, float(plan["params"][k]), lo, hi) for k, (lo, hi) in card["params"].items()]
    n_pr, m_pr = U.node("principle", "source", "principle", [U.port("a", "out"), U.port("b", "out")], pr_params,
                        label=card["domain"])
    m_pr.update({"principle": pid, "principle_params": list(card["params"]), "cond": cond})
    t0, t1 = plan["range"]

    def gate(nid):
        return U.node(nid, "mapper", "gate", [U.port("in", "in"), U.port("out", "out")],
                      [U.param("t0", t0, 0, duration), U.param("t1", t1, 0, duration), U.param("rest", 0.5, 0, 1)])
    dl = U.node("delay", "delay", "delay", [U.port("in", "in"), U.port("out", "out")], [U.param("init", 0.5, 0, 1)],
                delay={"amount": 1, "unit": "control-ticks"})
    mp = U.node("couple", "mapper", "map", [U.port("in", "in"), U.port("out", "out")],
                [U.param("sign", 1 if plan["sign"] == "+" else -1, -1, 1), U.param("gain", 1, 0, 2), U.param("offset", 0, -1, 1)])
    snd = U.node("sound", "audio", "sound", [U.port(plan["sound"], "in")], [], label=f"sound:{plan['sound']}")
    pic = U.node("picture", "visual", "picture", [U.port(plan["video"], "in")], [], label=f"picture:{plan['video']}")
    lead_node, lead_port = ("sound", plan["sound"]) if plan["lead"] == "sound" else ("picture", plan["video"])
    fol_node, fol_port = ("picture", plan["video"]) if follow == "video" else ("sound", plan["sound"])
    edges = [U.edge("e1", "principle", "a", "gate_lead", "in"), U.edge("e2", "gate_lead", "out", lead_node, lead_port),
             U.edge("e3", "principle", "a", "delay", "in"), U.edge("e4", "delay", "out", "couple", "in"),
             U.edge("e5", "couple", "out", "gate_follow", "in"), U.edge("e6", "gate_follow", "out", fol_node, fol_port)]
    intent = {"original": plan.get("brief"), "must": [f"{pid}:{plan['regime']}"], "must_not": plan.get("avoid", []),
              "options": [], "protected_ranges": []}
    return U.new_work(name, [(n_pr, m_pr), gate("gate_lead"), dl, mp, gate("gate_follow"), snd, pic], edges, duration,
                      intent=intent, seed=seed)


# ------------------------------------------------------------------ media
def render_audio(ctrl: dict, n_frames: int, fps: int, seed: int):
    """Granular synth. ctrl: param -> per-frame 0..1 curve (absent params rest at defaults)."""
    rng = np.random.default_rng(seed)
    duration = n_frames / fps
    n = int(duration * SR)
    out = np.zeros(n + SR)
    tf = np.arange(n_frames) / fps

    def get(k, t, default):
        return float(np.interp(t, tf, ctrl[k])) if k in ctrl else default
    L = int(0.04 * SR)
    k = np.arange(L) / SR
    win = np.hanning(L)
    t = 0.0
    while t < duration:
        rate = 6 + 54 * get("density", t, 0.3)
        freq = 220 * 2 ** (2 * get("pitch", t, 0.5) - 1)
        amp = 0.05 + 0.25 * get("loudness", t, 0.48)
        bright = get("timbre", t, 0.3)
        f = freq * (1 + 0.01 * rng.standard_normal())
        g = (np.sin(2 * np.pi * f * k) + bright * 0.5 * np.sin(6 * np.pi * f * k)
             + bright * 0.3 * np.sin(10 * np.pi * f * k)) * win * amp
        i0 = int(t * SR)
        out[i0:i0 + L] += g
        t += rng.exponential(1.0 / rate)
    out = out[:n]
    peak = float(np.abs(out).max()) if n else 0.0
    if peak > 0.89:
        out *= 0.89 / peak
    return out.astype(np.float32)


def write_wav(path, x):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def frames(ctrl: dict, lights: list, n_frames: int, seed: int):
    rng = np.random.default_rng(seed + 1)
    pos = rng.uniform([0, 0], [W, H], (600, 2))
    vel = rng.normal(0, 0.6, (600, 2))
    for i in range(n_frames):
        c = {k: float(v[i]) for k, v in ctrl.items()}
        count = int(40 + 500 * c.get("particles", 0.4))
        spread = 0.15 + 0.85 * c.get("spread", 0.45 / 0.85)
        lum = 0.25 + 0.75 * c.get("brightness", 0.55 / 0.75)
        col = np.array([0.4 + 0.6 * c["hue"], 0.65, 1.0 - 0.6 * c["hue"]]) if "hue" in c else np.array([0.35, 0.65, 1.0])
        pos = (pos + vel) % [W, H]
        p = pos[:count]
        p = np.stack([W / 2 + (p[:, 0] - W / 2) * spread, H / 2 + (p[:, 1] - H / 2) * spread], 1)
        img = np.zeros((H, W), np.float32)
        xi, yi = np.clip(p[:, 0].astype(int), 0, W - 2), np.clip(p[:, 1].astype(int), 0, H - 2)
        for dx in (0, 1):
            for dy in (0, 1):
                np.add.at(img, (yi + dy, xi + dx), 1.0)
        fr = np.clip(img, 0, 1)[..., None] * col[None, None, :] * lum
        for j, L in enumerate(lights):  # virtual fixtures drawn as lamps along the bottom edge
            x0 = 10 + j * 40
            fr[H - 18:H - 6, x0:x0 + 30, :] = float(L[i]) * np.array([1.0, 0.85, 0.6])
        yield (np.clip(fr, 0, 1) * 255).astype(np.uint8)


def measure_audio(x, n_frames, fps, param):
    hop = SR // fps
    out = []
    for i in range(n_frames):
        seg = x[max(0, i * hop - 2 * hop): i * hop + 2 * hop]
        if param in ("density", "loudness"):
            out.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
        elif param == "pitch":
            act = seg[np.abs(seg) > 1e-3]
            out.append(float(np.mean(np.abs(np.diff(np.signbit(act).astype(int))))) if len(act) > 2 else 0.0)
        else:
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            f = np.fft.rfftfreq(len(seg), 1 / SR)
            out.append(float((sp * f).sum() / (sp.sum() + 1e-9)))
    return np.array(out)


def flash_count(lum, fps):
    big = np.abs(np.diff(lum)) > 0.1 * max(lum.max(), 1e-6)
    return max([int(big[i:i + fps].sum()) for i in range(0, max(1, len(big) - fps))] or [0])


def corr(a, b, lag=0):
    a2, b2 = (a[:-lag], b[lag:]) if lag else (a, b)
    if len(a2) < 3 or a2.std() < 1e-9 or b2.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a2, b2)[0, 1])


def render_work(doc, out_dir, name="work", ablate_edges=()):
    """Run + render + measure. Returns (runtime result, observations from media, report)."""
    os.makedirs(out_dir, exist_ok=True)
    res = run(doc, ablate_edges)
    sig, n, fps = res["signals"], res["n_frames"], res["fps"]
    comp, mods = doc["composition"], doc["renat"]["modules"]

    def inputs(op_name):
        out = {}
        for nid in comp["nodeOrder"]:
            if mods[nid]["op"] == op_name:
                for k, v in sig.items():
                    if k.startswith(nid + "."):
                        out[k.split(".", 1)[1]] = np.clip(v, 0, 1)
        return out
    snd, pic = inputs("sound"), inputs("picture")
    lights = [sig[f"{nid}.intensity"] for nid in comp["nodeOrder"] if mods[nid]["op"] == "light"]
    seed = doc["renat"]["seed"]
    audio = render_audio(snd, n, fps, seed)
    wav, mp4 = os.path.join(out_dir, f"{name}.wav"), os.path.join(out_dir, f"{name}.mp4")
    write_wav(wav, audio)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(fps), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", mp4], stdin=subprocess.PIPE)
    h = hashlib.sha256()
    lit, lum, hue, lamp = [], [], [], []
    for fr in frames(pic, lights, n, seed):
        h.update(fr.tobytes())
        g = fr[:H - 20].astype(np.float32).mean(axis=2) / 255
        lit.append(int((g > 0.02).sum()))
        lum.append(float(g.mean()))
        hue.append(float(fr[:H - 20, :, 2].mean() - fr[:H - 20, :, 0].mean()))
        lamp.append([float(fr[H - 12, 10 + j * 40 + 15].mean() / 255) for j in range(len(lights))])
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    obs = {"audio": {p: measure_audio(audio, n, fps, p) for p in snd},
           "picture": {"particles": np.array(lit, float), "spread": np.array(lit, float), "brightness": np.array(lum),
                       "hue": np.array(hue)},
           "lamps": np.array(lamp) if lights else np.zeros((n, 0))}
    report = {
        "run_id": f"{doc['work_id']}-r{doc['revision']}-s{seed}" + ("-ablate" if ablate_edges else ""),
        "ucr_hash": U.doc_hash(doc), "revision": doc["revision"], "mode": "offline-render",
        "runtime_log": res["log"],
        "metrics": {"audio_peak": float(np.abs(audio).max()), "audio_finite": bool(np.isfinite(audio).all()),
                    "clipped_samples": int((np.abs(audio) >= 0.999).sum()),
                    "max_flashes_per_s": flash_count(np.array(lum), fps), "hue_std": float(np.std(hue))},
        "state_hash": h.hexdigest(), "artifact_refs": {"wav": wav, "mp4": mp4},
        "error_code": None if rc == 0 else f"ffmpeg_rc_{rc}", "warnings": [], "ablated_edges": list(ablate_edges),
    }
    avoid = doc["renat"]["intent"].get("must_not", [])
    if "strobe" in avoid and report["metrics"]["max_flashes_per_s"] > 3:
        report["warnings"].append("strobe constraint violated: >3 large luminance swings in 1 s")
    if "hue" in avoid and report["metrics"]["hue_std"] > 1.0:
        report["warnings"].append("hue constraint violated")
    json.dump({"ucr": doc, "report": report}, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1, default=float)
    return res, obs, report


def render(plan, cond, duration, out_dir, seed=1, name="work"):
    """Plan -> UCR -> runtime -> media, plus lead/follow coupling measured from the output."""
    doc = plan_work(plan, cond, duration, seed, name)
    res, obs, rep = render_work(doc, out_dir, name)
    a, v = obs["audio"][plan["sound"]], obs["picture"][plan["video"]]
    lead, fol = (a, v) if plan["lead"] == "sound" else (v, a)
    t = np.arange(res["n_frames"]) / res["fps"]
    inside = (t >= plan["range"][0]) & (t <= plan["range"][1])
    rep["metrics"].update({"corr_lead_follow_lag0": corr(lead[inside], fol[inside]),
                           "corr_lead_follow_lag1": corr(lead[inside], fol[inside], 1), "expected_sign": plan["sign"]})
    rep["sim"] = res["log"].get("principle", {})
    return doc, rep
