"""CREATE-1: a whole electronic/experimental piece as ONE Faust program (Table-native via an Act faust node):
voices from the full-stdlib program grammar (feedback, physical models, resonators, reverbs, time-varying modulation),
cast into roles by measured sound (not by name), a sectioned form with entrances/exits, per-voice space (pan + motion),
a causal coupling between voices (the motion voice's amplitude ducks the ground voice: sidechain), a shared hall.
Then an automatic technical critique per section (explicit sensory channels) and revision of the program, up to 3 rounds.
Every step is logged; the critique judges technical integrity and plan conformance only, never aesthetic quality.
  /home/claude/venv-diff/bin/python scripts/create/piece.py <out_dir> <seed> [--shards var/syn/tr1001 ...]
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("FQD_LIB", "full")
sys.path.append("/usr/local/lib/python3.13/site-packages")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "syn"))
import numpy as np  # noqa: E402

import faust_qd as Q  # noqa: E402
import gen as G  # noqa: E402

SR = 48000
DUR = 64.0
ROLES = ["ground", "body", "motion", "air"]
FORMS = {  # section boundaries (s) and which roles sound in each section (0..1 level)
    "accumulate": ([0, 12, 28, 46, 64], {"ground": [1, 1, 1, .6], "body": [0, 1, 1, .4], "motion": [0, 0, 1, .3], "air": [0, .5, 1, 1]}),
    "arch": ([0, 16, 32, 48, 64], {"ground": [.7, 1, 1, .7], "body": [1, 1, .5, 0], "motion": [0, 1, 1, 0], "air": [0, 0, 1, 1]}),
    "contrast": ([0, 14, 30, 44, 64], {"ground": [1, 0, 1, .5], "body": [0, 1, 0, 1], "motion": [1, 0, 1, 0], "air": [0, 1, .3, 1]}),
}


# ---------------- palette: measured roles from the rendered program corpus ----------------
def describe(mel):
    """mel [2,64,T] log-mel (mid, side) -> simple measured descriptors of the 4 s render."""
    m = mel[0].astype(np.float64); p = np.exp(m); e = p.sum(0)
    cen = float((p * np.arange(64)[:, None]).sum(0).mean() / (p.sum(0).mean() + 1e-9))
    flux = float(np.mean(np.clip(np.diff(m, axis=1), 0, None)))
    steady = float(1.0 / (np.std(np.log(e + 1e-9)) + 0.05))
    side = float(np.mean(np.exp(mel[1].astype(np.float64))) / (np.mean(p) + 1e-9))
    return {"centroid": cen, "flux": flux, "steady": steady, "side": side, "level": float(np.log(e.mean() + 1e-9))}


def palette(rows, mels, rng):
    D = [describe(m) for m in mels]
    z = {k: np.array([d[k] for d in D]) for k in D[0]}
    zs = {k: (v - v.mean()) / (v.std() + 1e-9) for k, v in z.items()}
    score = {"ground": -zs["centroid"] + zs["steady"], "body": -np.abs(zs["centroid"]) + 0.5 * zs["steady"] - 0.5 * np.abs(zs["flux"]),
             "motion": zs["flux"] - 0.3 * zs["steady"], "air": zs["centroid"] + 0.5 * zs["side"]}
    pick, used = {}, set()
    for role in ROLES:
        order = np.argsort(-score[role])[:60]; cands = [i for i in order if i not in used]
        i = int(rng.choice(cands[:20])); pick[role] = i; used.add(i)
    return pick, {r: D[i] for r, i in pick.items()}


# ---------------- the piece as one Faust program ----------------
def env_expr(bounds, levels, fade=3.0):
    """piecewise-linear section levels with crossfades, as a Faust expression of time t (seconds)."""
    terms = []
    for k, lv in enumerate(levels):
        a, b = bounds[k], bounds[k + 1]
        if lv <= 0:
            continue
        terms.append(f"{lv:.3f}*min(1,max(0,(t-{a - fade / 2:.2f})/{fade}))*min(1,max(0,({b + fade / 2:.2f}-t)/{fade}))")
    return "(" + ("+".join(terms) if terms else "0") + ")"


def program(spec):
    """spec: voices {role: {expr, gain, pan, pan_rate}}, form, duck, hall -> Faust source (stereo)."""
    bounds, lev = FORMS[spec["form"]]
    lines = ['import("stdfaust.lib");', "t = ba.time/48000;"]
    for r in ROLES:
        v = spec["voices"][r]
        body = Q.s2s(tuple_(v["expr"]))
        dc = "(_ <: _ - " + Q.lp1("20", "_") + ")"
        lines.append(f"{r}_raw = ({body}) : {dc} : max(-1) : min(1);")
        sg = spec.get("sect_gain") or [1.0] * len(lev[r])  # CREATE-3 frame v3: per-section gain applied after gamma
        lines.append(f"{r}_env = {env_expr(bounds, [(x ** spec.get('gamma', 1.0)) * v['gain'] * v.get('mute', 1) * g for x, g in zip(lev[r], sg)])};")
        pan = f"({v['pan']:.3f} + {v['pan_depth']:.3f}*os.osc({v['pan_rate']:.4f}))"
        lines.append(f"{r}_pan = max(0,min(1,{pan}));")
    # causal coupling: the motion voice's amplitude follower ducks the ground voice (sidechain)
    lines.append(f"duck(x, key) = x * (1 - {spec['duck']:.3f} * min(1, an.amp_follower(0.08, key)*4));")
    lines.append("ground_sig = duck(ground_raw*ground_env, motion_raw*motion_env);")
    for r in ROLES[1:]:
        lines.append(f"{r}_sig = {r}_raw*{r}_env;")
    lines.append("place(x, p) = x*sqrt(1-p), x*sqrt(p);")
    lines.append("dry = (" + ", ".join(f"place({r}_sig, {r}_pan)" for r in ROLES) + ") :> _, _;")
    h = spec["hall"]
    lines.append(f"hall = re.zita_rev1_stereo(0, 200, 3000, {h['t60']:.2f}, {h['t60'] * 0.8:.2f}, 48000);")
    tone = f"fi.lowpass(2, {spec.get('tone_hz', 16000):.0f})"
    lines.append(f"master(l, r) = l, r <: (_, _), (hall : *({h['send']:.3f}), *({h['send']:.3f})) :> *({spec['master']:.3f}), *({spec['master']:.3f}) : {tone}, {tone} : ma.tanh, ma.tanh;")
    lines.append("process = dry : master;")
    return "\n".join(lines)


def tuple_(e):
    return tuple(tuple_(x) if isinstance(x, list) else x for x in e) if isinstance(e, (list, tuple)) else e


def render(dsp):
    import dawdreamer as daw
    eng = daw.RenderEngine(SR, 1024); fp = eng.make_faust_processor("p")
    fp.set_dsp_string(dsp); eng.load_graph([(fp, [])]); eng.render(DUR)
    return eng.get_audio().astype(np.float64)


# ---------------- critique (technical integrity + plan conformance; no aesthetic claim) ----------------
def sect_stats(a, bounds):
    out = []
    for k in range(len(bounds) - 1):
        x = a[:, int(bounds[k] * SR):int(bounds[k + 1] * SR)]
        M = 0.5 * (x[0] + x[1]); S = 0.5 * (x[0] - x[1])
        rms = float(np.sqrt(np.mean(M ** 2)) + 1e-12)
        sp = np.abs(np.fft.rfft(M[: SR * 4] * np.hanning(min(len(M), SR * 4)))) + 1e-12; f = np.fft.rfftfreq(min(len(M), SR * 4), 1 / SR)
        out.append({"rms_db": round(20 * math.log10(rms), 2), "peak": round(float(np.abs(x).max()), 3),
                    "near_clip": round(float(np.mean(np.abs(x) > 0.97)), 5),
                    "centroid_hz": round(float((sp * f).sum() / sp.sum()), 1),
                    "low_share": round(float(sp[f < 150].sum() / sp.sum()), 3),
                    "side_mid_db": round(float(10 * math.log10((np.mean(S ** 2) + 1e-12) / (np.mean(M ** 2) + 1e-12))), 2)})
    return out


def stage_gains(spec, out):
    """Explain cause before fixing: render each role alone (others muted, no ducking change), measure its loudness
    where the form has it active, and set its gain so every voice sits near the same level (-24 dB RMS when active);
    then set the master so the loudest section is near -16 dB RMS. Returns the stem measurements."""
    bounds, lev = FORMS[spec["form"]]; meas = {}
    for r in ROLES:
        sp = json.loads(json.dumps(spec)); sp["hall"]["send"] = 0.0
        for o in ROLES:
            sp["voices"][o]["mute"] = 1 if o == r else 0
        a = render(program(sp)); st = sect_stats(a, bounds)
        act = [st[k]["rms_db"] for k in range(len(bounds) - 1) if lev[r][k] > 0.5]
        meas[r] = round(float(np.mean(act)) if act else -60.0, 2)
        if os.environ.get("CREATE_STAGING") == "peak":  # staging v2 (RESULTS-CRITIQUE-V2 addendum): also cap by the stem's own peak
            raw = sp; raw["master"] = 1.0
            pk = float(np.abs(render(program(raw).replace("ma.tanh, ma.tanh", "_, _"))).max()) + 1e-9
            meas[r + "_peak"] = round(pk, 4); meas[r + "_crest_db"] = round(20 * np.log10(pk) - meas[r], 1)
    for r in ROLES:
        g = spec["voices"][r]["gain"] * 10 ** ((-24 - meas[r]) / 20)
        if r + "_peak" in meas:  # a stem may not exceed -6 dBFS on its own before the master, whatever its RMS
            g = min(g, spec["voices"][r]["gain"] * 0.5 / meas[r + "_peak"])
        spec["voices"][r]["gain"] = round(float(np.clip(g, 0.02, 8.0)), 4)
    return meas


def critique(st, spec):
    """-> list of findings, each with the revision it implies (edits to spec)."""
    bounds, lev = FORMS[spec["form"]]
    plan_energy = [sum(lev[r][k] for r in ROLES) for k in range(len(bounds) - 1)]
    f = []
    for k, s in enumerate(st):
        if s["near_clip"] > 1e-3 or s["peak"] > 0.985:
            f.append({"section": k, "issue": "saturating master (tanh at the ceiling)", "fix": ("master", 10 ** ((-16 - max(x["rms_db"] for x in st)) / 20))})
        if s["rms_db"] < -40 and plan_energy[k] > 0.8:
            f.append({"section": k, "issue": f"section {k} nearly silent ({s['rms_db']} dB) though the form calls for sound", "fix": ("boost_section", k)})
        if s["centroid_hz"] > 4500 and s["rms_db"] > -26:
            f.append({"section": k, "issue": f"harsh: loud and bright (centroid {s['centroid_hz']} Hz)", "fix": ("tone", None)})
        if s["low_share"] > 0.75:
            f.append({"section": k, "issue": "low end dominates the spectrum (>75 % below 150 Hz)", "fix": ("gain", "ground", 0.7)})
        if s["side_mid_db"] < -25:
            f.append({"section": k, "issue": "almost mono", "fix": ("widen", None)})
    loud = [s["rms_db"] for s in st]
    order = np.argsort(plan_energy); got = np.array(loud)[order]
    if len(set(plan_energy)) > 1 and np.corrcoef(np.array(plan_energy)[order], got)[0, 1] < 0.3:
        f.append({"section": None, "issue": f"dynamic form does not follow the plan (levels {loud} vs plan energy {plan_energy})", "fix": ("follow_plan", None)})
    if max(loud) - min(loud) < 3 and len(set(plan_energy)) > 1:
        f.append({"section": None, "issue": "flat dynamics across sections (< 3 dB range)", "fix": ("contrast", None)})
    return f


def revise(spec, findings, st):
    spec = json.loads(json.dumps(spec)); done = []
    for fd in findings:
        kind = fd["fix"][0]
        if kind == "master":
            if "master" not in [d.split(":")[0] for d in done]:
                g = min(0.8, fd["fix"][1]); spec["master"] = round(spec["master"] * g, 4); done.append(f"master: gain ×{g:.2f} toward -16 dB RMS")
        elif kind == "gain":
            spec["voices"][fd["fix"][1]]["gain"] = round(spec["voices"][fd["fix"][1]]["gain"] * fd["fix"][2], 3); done.append(f"{fd['fix'][1]} gain ×{fd['fix'][2]}")
        elif kind == "boost_section":
            k = fd["fix"][1]; lev = FORMS[spec["form"]][1]
            if not spec.get("frame_v3"):  # CREATE-1/2 behaviour unchanged
                for r in ROLES:
                    if lev[r][k] > 0:
                        spec["voices"][r]["gain"] = round(min(4.0, spec["voices"][r]["gain"] * 1.6), 3)
                done.append(f"voices active in section {k} ×1.6")
            else:  # CREATE-3 frame fix (agent, 12-16): raise the quiet section only, after gamma (levels > 1 under gamma exploded: r22 v3b)
                sg = spec.setdefault("sect_gain", [1.0] * len(lev[ROLES[0]])); sg[k] = round(min(8.0, sg[k] * 2.0), 3)
                done.append(f"section {k}: section gain ×2 (that section only, after gamma)")
        elif kind == "widen" and "widen" not in [d.split(" ")[0] for d in done]:
            for r in ("body", "air"):
                spec["voices"][r]["pan_depth"] = round(min(0.5, spec["voices"][r]["pan_depth"] + 0.15), 3)
            done.append("wider body/air motion")
        elif kind == "tone":
            if "tone" not in [d.split(":")[0] for d in done]:
                spec["tone_hz"] = round(max(3000, spec.get("tone_hz", 16000) * 0.6)); spec["voices"]["air"]["gain"] = round(spec["voices"]["air"]["gain"] * 0.8, 4)
                done.append(f"tone: master lowpass to {spec['tone_hz']} Hz, air ×0.8")
        elif kind in ("follow_plan", "contrast"):
            if "contrast" not in [d.split(":")[0] for d in done]:
                spec["gamma"] = round(spec.get("gamma", 1.0) * 1.8, 3); done.append(f"contrast: section levels sharpened (gamma {spec['gamma']})")
            lev = FORMS[spec["form"]][1]
            if spec.get("frame_v3") and "constant layer" not in " ".join(done):  # CREATE-3 frame fix (agent, 12-16)
                for r in ROLES:
                    if min(lev[r]) >= 0.9:
                        spec["voices"][r]["gain"] = round(spec["voices"][r]["gain"] * 0.5, 4); done.append(f"constant layer: {r} ×0.5 (full level in every section)")
    return spec, sorted(set(done))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("seed", type=int)
    ap.add_argument("--shards", nargs="+", default=[f"var/syn/tr{s}" for s in range(1001, 1006)]); ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); random.seed(a.seed)
    rows, mels = [], []
    for p in a.shards:
        R = [json.loads(l) for l in open(p + ".jsonl")]; M = np.load(p + ".npy", mmap_mode="r")
        for r in R:
            if r["ok"]:
                rows.append(r); mels.append(M[r["k"]])
    pick, desc = palette(rows, mels, rng)
    form = list(FORMS)[a.seed % len(FORMS)]
    norm = {r: float(np.exp(-0.5 * (desc[r]["level"] - np.mean([d["level"] for d in desc.values()])))) for r in ROLES}
    spec = {"seed": a.seed, "form": form, "duck": round(float(rng.uniform(0.3, 0.8)), 3), "master": 0.9, "norm": norm,
            "hall": {"t60": round(float(rng.uniform(1.5, 6)), 2), "send": round(float(rng.uniform(0.15, 0.45)), 3)},
            "voices": {r: {"expr": rows[pick[r]]["expr"], "src": f"{rows[pick[r]]['seed']}:{rows[pick[r]]['i']}", "gain": 1.0,
                           "pan": round(float(rng.uniform(0.2, 0.8)), 3), "pan_depth": round(float(rng.uniform(0, 0.3)), 3),
                           "pan_rate": round(float(10 ** rng.uniform(-2, -0.5)), 4), "measured": desc[r]} for r in ROLES}}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = []
    spec0 = json.loads(json.dumps(spec))  # the naive version: no measurement, no critique (kept for blind comparison)
    a0 = render(program(spec0))
    import soundfile as sf
    sf.write(out / "naive.wav", a0.T.astype(np.float32), SR, subtype="PCM_16"); (out / "naive.dsp").write_text(program(spec0))
    log.append({"round": "naive", "sections": sect_stats(a0, FORMS[form][0]), "findings": [x["issue"] for x in critique(sect_stats(a0, FORMS[form][0]), spec0)]})
    log.append({"round": "stems", "voice_rms_db_when_active": stage_gains(spec, out)})
    for rnd in range(a.rounds + 1):
        dsp = program(spec); (out / f"v{rnd}.dsp").write_text(dsp)
        audio = render(dsp); st = sect_stats(audio, FORMS[form][0])
        import soundfile as sf
        sf.write(out / f"v{rnd}.wav", audio.T.astype(np.float32), SR, subtype="PCM_16")
        fds = critique(st, spec); entry = {"round": rnd, "sections": st, "findings": [x["issue"] for x in fds]}
        if not fds or rnd == a.rounds:
            log.append(entry); break
        spec, done = revise(spec, fds, st); entry["revisions"] = done; log.append(entry)
        print(json.dumps(entry), flush=True)
    (out / "spec.json").write_text(json.dumps(spec, indent=1)); (out / "log.json").write_text(json.dumps(log, indent=1))
    (out / "piece.act").write_text(Q.act_of(program(spec)).replace(f"duration={Q.DUR}", f"duration={int(DUR)}"))
    print(json.dumps({"out": str(out), "form": form, "rounds": len(log), "final_findings": log[-1]["findings"]}))


if __name__ == "__main__":
    main()
