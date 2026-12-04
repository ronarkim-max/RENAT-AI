"""Offline sound+video renderer for a RENAT plan (UCR v0 subset).

Time base: 48,000 ticks/s; audio at 48 kHz (1 tick = 1 sample), video at 30 fps
(1 frame = 1,600 ticks). One shared-state trace drives both media; the follower
reads the lead state with a one-frame delay, so the causal link is explicit.
Measurements are taken back from the rendered pixels and samples, not from the
plan, so the report can disagree with the plan.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import wave

import numpy as np

from .principles import FPS, simulate

SR = 48_000
TICKS_PER_FRAME = SR // FPS
W, H = 480, 270


def plan_to_ucr(plan: dict, cond: dict, duration: float, seed: int = 1) -> dict:
    """Wrap a validated plan into a UCR v0 document (graph with explicit causal edge)."""
    lead = plan["lead"]
    follow = "video" if lead == "sound" else "sound"
    return {
        "schema_version": "ucr-0.1",
        "work_id": hashlib.sha1(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12],
        "clock": {"ticks_per_s": SR, "audio_sr": SR, "fps": FPS, "duration_ticks": int(duration * SR)},
        "intent": {"must": [plan["principle"] + ":" + plan["regime"]], "must_not": plan.get("avoid", []),
                   "phase_ranges": [plan["range"]]},
        "graph": {
            "nodes": [
                {"id": "principle", "kind": plan["principle"], "params": plan["params"], "cond": cond},
                {"id": "lead", "kind": f"{lead}:{plan[lead]}"},
                {"id": "follow", "kind": f"{follow}:{plan[follow]}"},
            ],
            "edges": [{"from": "principle", "to": "lead", "delay_ticks": 0},
                      {"from": "lead", "to": "follow", "delay_ticks": TICKS_PER_FRAME, "sign": plan["sign"]}],
            "invariants": ["no same-tick cycle", "follower delay >= 1 frame"],
        },
        "seed": seed,
        "renderer_locks": {"renat.render": "0.1", "ffmpeg": "system"},
    }


def control_curves(plan, cond, duration, coupling=True):
    """Per-frame 0..1 control values for each medium."""
    obs, metrics, trace = simulate(plan["principle"], plan["params"], cond, duration)
    n = int(duration * FPS)
    tr = trace[np.linspace(0, len(trace) - 1, n).astype(int)]
    lead_c = np.clip(tr[:, 0], 0, 1)
    if coupling:
        delayed = np.concatenate([[lead_c[0]], lead_c[:-1]])  # 1-frame causal delay
        follow_c = delayed if plan["sign"] == "+" else 1 - delayed
    else:
        follow_c = np.full(n, 0.5)  # control condition: no shared state
    # outside the requested range both media rest at a neutral value
    t = np.arange(n) / FPS
    inside = (t >= plan["range"][0]) & (t <= plan["range"][1])
    lead_c = np.where(inside, lead_c, 0.5)
    follow_c = np.where(inside, follow_c, 0.5)
    curves = {"sound": lead_c, "video": follow_c} if plan["lead"] == "sound" else {"video": lead_c, "sound": follow_c}
    return curves, {"observed_regime": obs, **metrics}


def render_audio(plan, s_curve, duration, seed):
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    out = np.zeros(n + SR, dtype=np.float64)
    param = plan["sound"]
    t_frame = np.arange(len(s_curve)) / FPS
    t = 0.0
    while t < duration:
        c = float(np.interp(t, t_frame, s_curve))
        rate = 6 + (54 * c if param == "density" else 18)       # grains per second
        freq = 220 * 2 ** ((2 * c - 1) if param == "pitch" else 0)
        amp = 0.05 + (0.25 * c if param == "loudness" else 0.12)
        bright = c if param == "timbre" else 0.3
        L = int(0.04 * SR)
        k = np.arange(L) / SR
        f = freq * (1 + 0.01 * rng.standard_normal())
        g = np.sin(2 * np.pi * f * k) + bright * 0.5 * np.sin(2 * np.pi * 3 * f * k) + bright * 0.3 * np.sin(2 * np.pi * 5 * f * k)
        g *= np.hanning(L) * amp
        i0 = int(t * SR)
        out[i0:i0 + L] += g
        t += rng.exponential(1.0 / rate)
    out = out[:n]
    peak = float(np.abs(out).max())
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


def video_frames(plan, v_curve, seed):
    rng = np.random.default_rng(seed + 1)
    param = plan["video"]
    maxp = 600
    pos = rng.uniform([0, 0], [W, H], (maxp, 2))
    vel = rng.normal(0, 0.6, (maxp, 2))
    yy, xx = np.mgrid[0:H, 0:W]
    base_hue = np.array([0.35, 0.65, 1.0])  # fixed colour when hue is not the target
    for i, c in enumerate(v_curve):
        c = float(c)
        count = int(40 + (500 * c if param == "particles" else 200))
        spread = 0.15 + (0.85 * c if param == "spread" else 0.45)
        lum = 0.25 + (0.75 * c if param == "brightness" else 0.55)
        if param == "hue":
            col = np.array([0.4 + 0.6 * c, 0.65, 1.0 - 0.6 * c])
        else:
            col = base_hue
        pos = (pos + vel) % [W, H]
        cx, cy = W / 2, H / 2
        p = pos[:count]
        p = np.stack([cx + (p[:, 0] - cx) * spread, cy + (p[:, 1] - cy) * spread], 1)
        img = np.zeros((H, W), np.float32)
        xi = np.clip(p[:, 0].astype(int), 0, W - 2)
        yi = np.clip(p[:, 1].astype(int), 0, H - 2)
        for dx in (0, 1):
            for dy in (0, 1):
                np.add.at(img, (yi + dy, xi + dx), 1.0)
        img = np.clip(img, 0, 1) * lum
        frame = (img[..., None] * col[None, None, :] * 255).astype(np.uint8)
        yield frame


def measure_audio(x, duration, param="loudness"):
    """Per-frame observation from the rendered samples (not from the plan).
    density/loudness -> RMS, pitch -> zero-crossing rate, timbre -> spectral centroid."""
    n = int(duration * FPS)
    hop = TICKS_PER_FRAME
    win = 4 * hop  # 4-frame window so sparse grains are seen
    out = []
    for i in range(n):
        seg = x[max(0, i * hop - win // 2): i * hop + win // 2]
        if param in ("density", "loudness"):
            out.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
        elif param == "pitch":
            act = seg[np.abs(seg) > 1e-3]
            out.append(float(np.mean(np.abs(np.diff(np.signbit(act)))) if len(act) > 2 else 0.0))
        else:
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            f = np.fft.rfftfreq(len(seg), 1 / SR)
            out.append(float((sp * f).sum() / (sp.sum() + 1e-9)))
    return np.array(out)


def measure_frame(fr):
    g = fr.astype(np.float32).mean(axis=2) / 255
    lit = g > 0.02
    return {"lum": float(g.mean()), "lit_px": int(lit.sum()), "hue_b_minus_r": float(fr[..., 2].mean() - fr[..., 0].mean())}


def flash_count(lum, fps=FPS):
    """Count large luminance swings within any one second (photosensitivity proxy)."""
    d = np.diff(lum)
    big = np.abs(d) > 0.1 * max(lum.max(), 1e-6)
    worst = 0
    for i in range(0, max(1, len(big) - fps)):
        worst = max(worst, int(big[i:i + fps].sum()))
    return worst


def render(plan, cond, duration, out_dir, seed=1, coupling=True, name="work", curves_override=None):
    os.makedirs(out_dir, exist_ok=True)
    ucr = plan_to_ucr(plan, cond, duration, seed)
    if curves_override is not None:
        curves, sim_m = curves_override, {"observed_regime": "override"}
    else:
        curves, sim_m = control_curves(plan, cond, duration, coupling)
    audio = render_audio(plan, curves["sound"], duration, seed)
    wav = os.path.join(out_dir, f"{name}.wav")
    mp4 = os.path.join(out_dir, f"{name}.mp4")
    write_wav(wav, audio)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    vm = []
    h = hashlib.sha256()
    for fr in video_frames(plan, curves["video"], seed):
        vm.append(measure_frame(fr))
        h.update(fr.tobytes())
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    t = np.arange(int(duration * FPS)) / FPS
    a_sig = measure_audio(audio, duration, plan["sound"])
    v_lit = np.array([m["lit_px"] for m in vm], float)
    v_lum = np.array([m["lum"] for m in vm], float)
    v_sig = {"particles": v_lit, "spread": v_lit, "brightness": v_lum,
             "hue": np.array([m["hue_b_minus_r"] for m in vm])}[plan["video"]]

    lead_sig, follow_sig = (a_sig, v_sig) if plan["lead"] == "sound" else (v_sig, a_sig)

    def corr_lag(a, b, lag):
        a2, b2 = (a[:-lag], b[lag:]) if lag else (a, b)
        if a2.std() < 1e-9 or b2.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(a2, b2)[0, 1])

    inside = (t >= plan["range"][0]) & (t <= plan["range"][1])
    outside = ~inside
    report = {
        "run_id": ucr["work_id"] + f"-s{seed}" + ("" if coupling else "-nocouple"),
        "ucr_hash": hashlib.sha256(json.dumps(ucr, sort_keys=True).encode()).hexdigest(),
        "adapter_ref": "renat.render offline 0.1",
        "mode": "offline-render",
        "timebase": {"ticks_per_s": SR, "fps": FPS},
        "sim": sim_m,
        "metrics": {
            "audio_peak": float(np.abs(audio).max()),
            "audio_finite": bool(np.isfinite(audio).all()),
            "clipped_samples": int((np.abs(audio) >= 0.999).sum()),
            "corr_lead_follow_lag0": corr_lag(lead_sig[inside], follow_sig[inside], 0),
            "corr_lead_follow_lag1": corr_lag(lead_sig[inside], follow_sig[inside], 1),
            "expected_sign": plan["sign"],
            "video_rel_change_outside_range": float(np.std(v_sig[outside]) / (abs(np.mean(v_sig[outside])) + 1e-9)) if outside.any() else 0.0,
            "max_flashes_per_s": flash_count(v_lum),
            "hue_std": float(np.std([m["hue_b_minus_r"] for m in vm])),
        },
        "state_hash": h.hexdigest(),
        "artifact_refs": {"wav": wav, "mp4": mp4},
        "error_code": None if rc == 0 else f"ffmpeg_rc_{rc}",
        "warnings": [],
    }
    if "strobe" in plan.get("avoid", []) and report["metrics"]["max_flashes_per_s"] > 3:
        report["warnings"].append("strobe constraint violated: >3 large luminance swings in 1 s")
    if "hue" in plan.get("avoid", []) and report["metrics"]["hue_std"] > 1.0:
        report["warnings"].append("hue constraint violated")
    json.dump({"ucr": ucr, "report": report}, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1)
    return ucr, report
