"""Creative Bench V2 — execution-graded, tiered, anti-ceiling. (V1 `plan-rai-v1` stays untouched.)

A system receives only the brief text and must return a plan_v2 program. The grader compiles it,
EXECUTES it in Creative World and scores measured properties of the rendered media:
  structure  – an acceptable principle is used (any law kind implementing the described mechanism)
  media      – required media kinds are actually produced
  causal     – counterfactually perturbing the principle changes the required media (no decoration)
  property   – the executed output shows the behaviour the brief asks for (periodicity, lag, …)
Tiers: T1 known principle/known media · T2 known principle/new media combination ·
       T3 principle never named, only its mechanism described · T4 composition of two principles.
Human aesthetic judgement is NOT scored here; see corpus.blind_kit (pending human raters).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .compile import compile_plan, media_kinds, perturbed
from .util import ContractError, sha256_file, sha256_obj
from .world import CONTROL_HZ, execute

BENCH_NAME = "creative-bench-v2"
TIERS = ("T1", "T2", "T3", "T4")
TRAIN_PRINCIPLES = {"resource_competition", "lotka_volterra", "wind_rotor", "damped_oscillator"}
HELDOUT_PRINCIPLES = {"sir", "kuramoto", "gray_scott"}

# ------------------------------------------------------------------ envelopes & properties
def _smooth(x, s=0.1):
    k = max(1, int(s * CONTROL_HZ))
    return np.convolve(np.pad(x, (k, k), mode="edge"), np.ones(k) / k, mode="same")[k:-k]


def envelopes(res: dict, kinds: dict[str, str], n: int) -> dict[str, np.ndarray]:
    env = {}
    for mid, kind in kinds.items():
        if kind in env:
            continue
        if kind == "sound":
            a = res["outputs"][f"{mid}.audio"]
            a = np.abs(a).mean(1) if a.ndim == 2 else np.abs(a)
            w = max(1, len(a) // n)
            e = np.sqrt((a[: w * n].reshape(n, w) ** 2).mean(1))
        elif kind == "image":
            fr = res["outputs"][f"{mid}.frames"]
            m = fr.reshape(len(fr), -1).mean(1)
            e = np.interp(np.linspace(0, len(m) - 1, n), np.arange(len(m)), m)
        elif kind == "light":
            e = res["outputs"][f"{mid}.light"]
        elif kind == "space":
            pts = res["outputs"][f"{mid}.points"]
            e = np.full(n, float(pts.std()))
        else:
            continue
        env[kind] = _smooth(np.asarray(e, float))
    return env


def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def _autocorr_peak(x, lo, hi):
    x = _z(x)
    if not x.any():
        return 0.0
    best = 0.0
    for lag in range(max(1, int(lo * CONTROL_HZ)), min(len(x) - 2, int(hi * CONTROL_HZ))):
        best = max(best, float(np.mean(x[:-lag] * x[lag:])))
    return best


def _xcorr(a, b, lo, hi):
    a, b = _z(a), _z(b)
    best, at = -1.0, 0.0
    for lag in range(int(lo * CONTROL_HZ), int(hi * CONTROL_HZ) + 1):
        c = float(np.mean(a[: len(a) - lag] * b[lag:])) if lag else float(np.mean(a * b))
        if c > best:
            best, at = c, lag / CONTROL_HZ
    return best, at


def _clip(x):
    return float(np.clip(x, 0.0, 1.0))


def prop_score(prop: dict, env: dict) -> float:
    t = prop["type"]
    need = [prop[k] for k in ("a", "b") if k in prop]
    if any(k not in env for k in need):
        return 0.0
    a = env[prop["a"]]
    if t == "periodic":
        return _clip((_autocorr_peak(a, prop["lo"], prop["hi"]) - 0.15) / 0.45)
    if t == "lagged":
        c, _ = _xcorr(a, env[prop["b"]], prop["lo"], prop["hi"])
        c0, _ = _xcorr(a, env[prop["b"]], 0, 0)
        return _clip((c - 0.2) / 0.5) * (1.0 if c > c0 + 0.02 else 0.5)
    if t == "anti":
        return _clip(-float(np.mean(_z(a) * _z(env[prop["b"]]))) / 0.6)
    if t == "pos":
        return _clip(float(np.mean(_z(a) * _z(env[prop["b"]]))) / 0.6)
    if t == "rise_fall":
        n = len(a)
        pk = int(np.argmax(a))
        rng = a.max() - a.min()
        if rng < 1e-9:
            return 0.0
        conds = [0.1 * n < pk < 0.85 * n, a[-1] < a.max() - 0.3 * rng, a[0] < a.max() - 0.3 * rng]
        return sum(conds) / 3
    if t == "increasing":
        q = len(a) // 4
        rng = a.max() - a.min()
        return _clip((a[-q:].mean() - a[:q].mean()) / (0.3 * rng)) if rng > 1e-9 else 0.0
    if t == "periodicity_gain":
        h = len(a) // 2
        g = _autocorr_peak(a[h:], prop["lo"], prop["hi"]) - _autocorr_peak(a[:h], prop["lo"], prop["hi"])
        return _clip(g / 0.3)
    raise ContractError(f"unknown property {t}")


# ------------------------------------------------------------------ grading
def grade(case: dict, plan: dict | None) -> dict:
    out = {"id": case["id"], "tier": case["tier"], "family": case["family"], "valid": False,
           "structure": 0.0, "media": 0.0, "causal": 0.0, "property": 0.0, "error": None}
    if plan is None:
        out["error"] = "no plan"
        out["score"] = 0.0
        return out
    try:
        doc = compile_plan(plan, work_id=case["id"], intent=case["brief"], seed=case["seed"], duration_s=case["duration_s"])
        res = execute(doc)
    except (ContractError, KeyError, TypeError, ValueError, IndexError) as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
        out["score"] = 0.0
        return out
    out["valid"] = True
    kinds = media_kinds(plan)
    n = int(round(case["duration_s"] * CONTROL_HZ))
    env = envelopes(res, kinds, n)
    used = {lw["kind"] for lw in plan.get("laws", [])}
    req = case["principles"]  # list of acceptable-kind groups, all groups required
    out["structure"] = float(np.mean([bool(used & set(g)) for g in req]))
    out["media"] = float(np.mean([k in kinds.values() for k in case["media"]]))
    # causal matrix d[g][m]: change of required medium m when principle group g is perturbed.
    # Every principle must move some required medium AND every required medium must be moved by
    # some principle (a medium driven by a constant source, or a decorative law, scores 0 there).
    mat = []
    for g in req:
        row = {m: 0.0 for m in case["media"]}
        for lw in [lw for lw in plan["laws"] if lw["kind"] in g]:
            try:
                res2 = execute(compile_plan(perturbed(plan, lw["id"], CF[lw["kind"]]), work_id=case["id"] + "-cf",
                                            seed=case["seed"], duration_s=case["duration_s"]))
            except ContractError:
                continue
            env2 = envelopes(res2, kinds, n)
            for m in case["media"]:
                if m in env and m in env2:
                    d = float(np.mean(np.abs(env[m] - env2[m])) / (np.ptp(env[m]) + 1e-6))
                    row[m] = max(row[m], _clip(d / 0.1))
        mat.append(row)
    if mat:
        by_principle = np.mean([max(r.values()) for r in mat])
        by_medium = np.mean([max(r[m] for r in mat) for m in case["media"]])
        out["causal"] = float(0.5 * by_principle + 0.5 * by_medium)
    out["property"] = float(np.mean([prop_score(p, env) for p in case["props"]])) if case["props"] else 1.0
    out["score"] = round(0.15 * out["structure"] + 0.15 * out["media"] + 0.3 * out["causal"] + 0.4 * out["property"], 4)
    return out


# counterfactual perturbations per principle (multiplicative tuples or absolute values)
CF = {
    "resource_competition": {"budget": ("x", 0.4)},
    "fixed_budget": {"budget": ("x", 0.4)},
    "constant_playback": {"level": ("x", 0.4)},
    "lotka_volterra": {"alpha": ("x", 1.8), "gamma": ("x", 0.6)},
    "wind_rotor": {"cp": ("x", 0.3)},
    "damped_oscillator": {"freq_hz": ("x", 1.7)},
    "sir": {"beta": ("x", 0.35)},
    "kuramoto": {"k_scale": ("x", 0.0)},
    "gray_scott": {"k": ("x", 1.08)},
    "linear_map": {"out_hi": ("x", 0.5)},
}


def summarize(rows: list[dict]) -> dict:
    by = {}
    for t in TIERS:
        r = [x["score"] for x in rows if x["tier"] == t]
        if r:
            by[t] = round(float(np.mean(r)), 4)
    comp = {k: round(float(np.mean([x[k] for x in rows])), 4) for k in ("structure", "media", "causal", "property")}
    fams = sorted({x["family"] for x in rows})
    fam = {f: float(np.mean([x["score"] for x in rows if x["family"] == f])) for f in fams}
    return {"n": len(rows), "score": round(float(np.mean([x["score"] for x in rows])), 4), "by_tier": by,
            "components": comp, "valid_rate": round(float(np.mean([x["valid"] for x in rows])), 4),
            "saturated_tiers": [t for t, v in by.items() if v >= 0.95], "by_family": fam}


def cluster_bootstrap(a_rows, b_rows, seed=0, n_boot=2000):
    """Paired bootstrap resampling FAMILIES (not cases) — cases inside a family are correlated."""
    fams = sorted({r["family"] for r in a_rows})
    A = {f: np.mean([r["score"] for r in a_rows if r["family"] == f]) for f in fams}
    B = {f: np.mean([r["score"] for r in b_rows if r["family"] == f]) for f in fams}
    d = np.array([A[f] - B[f] for f in fams])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci95": [float(lo), float(hi)], "families": len(fams)}


# ------------------------------------------------------------------ case construction
def _src(i, shape, **kw):
    return {"id": i, "shape": shape, **kw}


def _law(i, kind, mode="artistic", **params):
    return {"id": i, "kind": kind, "mode": mode, "params": params}


def _med(i, t, **params):
    return {"id": i, "type": t, "params": params}


def _families():
    """16 families. Each: tier, principle groups, media kinds, props, reference plan, brief variants."""
    F = []
    F.append(dict(fam="F01-competition-sound-image", tier="T1", principles=[["resource_competition"]],
                  media=["sound", "image"], props=[{"type": "anti", "a": "sound", "b": "image"}],
                  ref={"sources": [_src("da", "const", base=0.5), _src("db", "ramp", base=0.0, peak=1.5, t0=0.5)],
                       "laws": [_law("eco", "resource_competition")],
                       "media": [_med("snd", "granular_audio", grain_rate_max=300), _med("img", "particle_video", spawn_max=30, life_frames=8)],
                       "routes": [["da.out", "eco.demand_a"], ["db.out", "eco.demand_b"], ["eco.share_a", "snd.density"],
                                  ["eco.share_b", "img.density"]]},
                  briefs=["두 매체가 한정된 공유 예산을 수요에 비례해 나눠 가진다. 영상의 수요가 점점 커질 때 소리는 그만큼 물러나야 한다.",
                          "Sound and image split one scarce budget in proportion to demand; as the image demands more, the sound must recede.",
                          "희소한 자원 경쟁: 입자 영상이 커질수록 그레인 소리가 줄어드는 작품."]))
    F.append(dict(fam="F02-ecology-sound-light", tier="T1", principles=[["lotka_volterra"]],
                  media=["sound", "light"], props=[{"type": "periodic", "a": "sound", "lo": 0.8, "hi": 4.0},
                                                   {"type": "lagged", "a": "sound", "b": "light", "lo": 0.1, "hi": 2.0}],
                  ref={"laws": [_law("lv", "lotka_volterra", time_scale=4.0)],
                       "media": [_med("snd", "granular_audio"), _med("lamp", "light")],
                       "routes": [["lv.prey", "snd.density"], ["lv.predator", "lamp.intensity"]]},
                  briefs=["피식자 개체군은 소리의 밀도, 포식자는 빛이 된다. 둘은 순환하며 빛이 소리를 뒤따른다.",
                          "Prey becomes sound density and predators become light; the populations cycle and the light chases the sound.",
                          "포식-피식 순환을 소리와 조명으로: 소리가 차오르면 조금 뒤 빛이 차오른다."]))
    F.append(dict(fam="F03-wind-light-image", tier="T1", principles=[["wind_rotor"]], media=["light", "image"],
                  props=[{"type": "pos", "a": "light", "b": "image"}],
                  ref={"sources": [_src("w", "gusts", base=6.0, peak=12.0, smooth_s=0.6)],
                       "laws": [_law("rot", "wind_rotor", "physical"),
                                _law("pw", "linear_map", in_lo=0, in_hi=40, out_lo=0, out_hi=1),
                                _law("om", "linear_map", in_lo=0, in_hi=120, out_lo=0, out_hi=1)],
                       "media": [_med("lamp", "light"), _med("img", "particle_video")],
                       "routes": [["w.out", "rot.wind"], ["rot.power", "pw.in"], ["rot.omega", "om.in"],
                                  ["pw.out", "lamp.intensity"], ["om.out", "img.density"]]},
                  briefs=["돌풍이 회전체를 돌리고, 회전에서 나온 전력은 빛, 회전 속도는 입자 영상이 된다.",
                          "Gusts spin a rotor; its electrical power lights a lamp and its speed drives particles.",
                          "바람-기계 장치: 바람이 셀수록 빛과 입자가 함께 강해진다(물리적으로 타당하게)."]))
    F.append(dict(fam="F04-resonance-light-sound", tier="T1", principles=[["damped_oscillator"]], media=["light", "sound"],
                  props=[{"type": "periodic", "a": "light", "lo": 0.3, "hi": 0.8}],
                  ref={"sources": [_src("f", "step", base=0.0, peak=40.0, t0=0.2)],
                       "laws": [_law("osc", "damped_oscillator", "physical", freq_hz=2.0, zeta=0.03),
                                _law("m", "linear_map", in_lo=0, in_hi=0.5, out_lo=0, out_hi=1)],
                       "media": [_med("lamp", "light"), _med("snd", "granular_audio")],
                       "routes": [["f.out", "osc.force"], ["osc.position", "m.in"], ["m.out", "lamp.intensity"],
                                  ["osc.energy", "snd.density"]]},
                  briefs=["한 번 밀린 공진체가 감쇠하며 흔들린다. 위치는 빛의 깜박임, 에너지는 소리가 된다.",
                          "A resonator is pushed once and rings down; its position flickers a light, its energy becomes sound.",
                          "공진과 감쇠를 빛의 맥동으로 보여주는 작품."]))
    # T2 — known principles, new media combinations
    F.append(dict(fam="F05-competition-modal-light", tier="T2", principles=[["resource_competition"]], media=["sound", "light"],
                  props=[{"type": "anti", "a": "sound", "b": "light"}],
                  ref={"sources": [_src("da", "const", base=0.4), _src("db", "ramp", base=0.0, peak=3.0, t0=0.3)],
                       "laws": [_law("eco", "resource_competition")],
                       "media": [_med("snd", "modal_audio", rate_max=40.0, decay_s=0.15), _med("lamp", "light")],
                       "routes": [["da.out", "eco.demand_a"], ["db.out", "eco.demand_b"], ["eco.share_a", "snd.excite"],
                                  ["eco.share_b", "lamp.intensity"]]},
                  briefs=["타악 공명음과 빛이 하나의 희소한 예산을 다툰다. 빛이 더 많이 원할수록 타격음은 드물어진다.",
                          "Struck resonant tones and a lamp compete for one scarce budget; as the light wants more, strikes thin out."]))
    F.append(dict(fam="F06-ecology-stereo-image", tier="T2", principles=[["lotka_volterra"]], media=["sound", "image"],
                  props=[{"type": "periodic", "a": "image", "lo": 0.8, "hi": 4.0}],
                  ref={"laws": [_law("lv", "lotka_volterra", time_scale=8.0)],
                       "media": [_med("g", "granular_audio", grain_rate_max=300), _med("st", "stereo_pan"), _med("img", "particle_video", spawn_max=40, life_frames=6)],
                       "routes": [["lv.predator", "g.density"], ["g.audio", "st.audio"], ["lv.prey", "st.pan"],
                                  ["lv.prey", "img.density"]]},
                  briefs=["피식자가 좌우로 소리를 움직이고 입자 영상의 밀도가 된다. 포식자는 소리의 밀도. 개체군 순환이 보여야 한다.",
                          "Prey pans the sound left-right and drives particle density; predators set the sound density; the cycle must be visible."]))
    F.append(dict(fam="F07-wind-modal-light", tier="T2", principles=[["wind_rotor"]], media=["sound", "light"],
                  props=[{"type": "pos", "a": "sound", "b": "light"}],
                  ref={"sources": [_src("w", "gusts", base=6.0, peak=12.0, smooth_s=0.6)],
                       "laws": [_law("rot", "wind_rotor", "physical"),
                                _law("om", "linear_map", in_lo=0, in_hi=120, out_lo=0, out_hi=1),
                                _law("pw", "linear_map", in_lo=0, in_hi=40, out_lo=0, out_hi=1)],
                       "media": [_med("snd", "modal_audio", rate_max=10.0), _med("lamp", "light")],
                       "routes": [["w.out", "rot.wind"], ["rot.omega", "om.in"], ["rot.power", "pw.in"],
                                  ["om.out", "snd.excite"], ["pw.out", "lamp.intensity"]]},
                  briefs=["풍차의 회전이 종을 치고, 발전된 전력은 등불이 된다. 바람이 셀수록 둘 다 강해진다.",
                          "A wind rotor strikes bells as it spins and its power feeds a lamp; stronger wind, stronger both."]))
    F.append(dict(fam="F08-resonance-image-stereo", tier="T2", principles=[["damped_oscillator"]], media=["image", "sound"],
                  props=[{"type": "periodic", "a": "image", "lo": 0.3, "hi": 0.8}],
                  ref={"sources": [_src("f", "step", base=0.0, peak=40.0, t0=0.2)],
                       "laws": [_law("osc", "damped_oscillator", "physical", freq_hz=2.0, zeta=0.03),
                                _law("m", "linear_map", in_lo=0, in_hi=0.5, out_lo=0, out_hi=1)],
                       "media": [_med("img", "particle_video", spawn_max=40, life_frames=4), _med("g", "granular_audio", grain_rate_max=300),
                                 _med("st", "stereo_pan")],
                       "routes": [["f.out", "osc.force"], ["osc.position", "m.in"], ["m.out", "img.density"],
                                  ["osc.energy", "g.density"], ["g.audio", "st.audio"], ["m.out", "st.pan"]]},
                  briefs=["울리는 공진체의 진동이 입자 분출과 소리의 좌우 흔들림이 된다.",
                          "A ringing resonator makes particles pulse and swings the sound between the speakers."]))
    # T3 — principle described by mechanism only (never named in training)
    F.append(dict(fam="F09-contagion-sound-light", tier="T3", principles=[["sir"]], media=["sound", "light"],
                  props=[{"type": "rise_fall", "a": "sound"}, {"type": "increasing", "a": "light"}],
                  ref={"laws": [_law("ep", "sir", beta=3.0, gamma=0.6, time_scale=3.0)],
                       "media": [_med("snd", "granular_audio"), _med("lamp", "light")],
                       "routes": [["ep.infected", "snd.density"], ["ep.recovered", "lamp.intensity"]]},
                  briefs=["접촉으로 옮겨 가며 퍼지다가 회복과 함께 잦아드는 확산의 곡선. 퍼지는 중인 것은 소리, 회복된 것은 차오르는 빛.",
                          "Something spreads by contact, peaks, then fades as carriers recover: the currently-carrying become sound, the recovered a rising light."]))
    F.append(dict(fam="F10-sync-pulse-space", tier="T3", principles=[["kuramoto"]], media=["sound", "space"],
                  props=[{"type": "periodicity_gain", "a": "sound", "lo": 0.4, "hi": 1.2}],
                  ref={"sources": [_src("k", "ramp", base=0.0, peak=1.0, t0=0.5)],
                       "laws": [_law("sync", "kuramoto", k_scale=6.0)],
                       "media": [_med("pl", "pulse_audio"), _med("pc", "pointcloud")],
                       "routes": [["k.out", "sync.coupling"], ["sync.phases", "pl.phases"], ["sync.phases", "pc.phases"]]},
                  briefs=["제각각 다른 박자로 깜박이던 반딧불이들이 서로를 느끼는 힘이 커지며 박자를 맞춘다. 각자의 박동은 소리, 위상은 3차원 조형.",
                          "Fireflies flashing at their own rates feel each other more and more until their rhythm locks; each beat is a click, the phases a 3D sculpture."]))
    F.append(dict(fam="F11-morphogenesis-image-light", tier="T3", principles=[["gray_scott"]], media=["image", "light"],
                  props=[{"type": "increasing", "a": "light"}],
                  ref={"sources": [_src("fd", "const", base=0.035)],
                       "laws": [_law("rd", "gray_scott")],
                       "media": [_med("fv", "field_video"), _med("lamp", "light")],
                       "routes": [["fd.out", "rd.feed"], ["rd.field", "fv.field"], ["rd.coverage", "lamp.intensity"]]},
                  briefs=["두 물질이 서로 다른 속도로 퍼지며 반응해 반점과 줄무늬가 스스로 자라난다. 무늬는 영상, 무늬가 덮은 면적은 빛.",
                          "Two substances diffuse at different speeds and react, growing spots and stripes by themselves; the pattern is video, its coverage a light."]))
    F.append(dict(fam="F12-contagion-image-modal", tier="T3", principles=[["sir"]], media=["image", "sound"],
                  props=[{"type": "rise_fall", "a": "image"}],
                  ref={"laws": [_law("ep", "sir", beta=3.0, gamma=0.6, time_scale=3.0)],
                       "media": [_med("img", "particle_video", spawn_max=20), _med("snd", "modal_audio")],
                       "routes": [["ep.infected", "img.density"], ["ep.recovered", "snd.excite"]]},
                  briefs=["소문이 사람에서 사람으로 번지다 잊혀진다. 지금 소문을 나르는 이들은 입자, 이미 잊은 이들은 종소리.",
                          "A rumour passes person to person until people lose interest: active spreaders are particles, those who moved on ring bells."]))
    # T4 — composition of two principles
    F.append(dict(fam="F13-contagion-drives-sync", tier="T4", principles=[["sir"], ["kuramoto"]], media=["sound", "light"],
                  props=[{"type": "periodicity_gain", "a": "sound", "lo": 0.4, "hi": 1.2}],
                  ref={"laws": [_law("ep", "sir", beta=3.0, gamma=0.3, time_scale=0.8), _law("sync", "kuramoto", k_scale=8.0)],
                       "media": [_med("pl", "pulse_audio"), _med("lamp", "light")],
                       "routes": [["ep.infected", "sync.coupling"], ["sync.phases", "pl.phases"], ["sync.order", "lamp.intensity"]]},
                  briefs=["번져 가는 열기가 군중을 묶는다: 퍼지는 정도가 진동자들 사이의 결합이 되어 박자가 맞아 가고, 맞춰진 정도는 빛이 된다.",
                          "A spreading fever binds a crowd: how far it has spread becomes the coupling between oscillators, so their beat aligns; the alignment is light."]))
    F.append(dict(fam="F14-ecology-feeds-pattern", tier="T4", principles=[["lotka_volterra"], ["gray_scott"]], media=["image", "sound"],
                  props=[{"type": "periodic", "a": "sound", "lo": 0.8, "hi": 4.0}],
                  ref={"laws": [_law("lv", "lotka_volterra", time_scale=4.0),
                                _law("m", "linear_map", in_lo=0, in_hi=1, out_lo=0.02, out_hi=0.05), _law("rd", "gray_scott")],
                       "media": [_med("fv", "field_video"), _med("snd", "granular_audio")],
                       "routes": [["lv.prey", "m.in"], ["m.out", "rd.feed"], ["rd.field", "fv.field"], ["lv.predator", "snd.density"]]},
                  briefs=["피식자의 번성이 화학 무늬에 먹이를 공급하고, 포식자는 소리가 된다. 생태 순환과 자라는 무늬가 함께.",
                          "Thriving prey feeds a reaction-diffusion pattern while predators become sound: an ecological cycle and a growing pattern together."]))
    F.append(dict(fam="F15-contagion-vs-ecology-compete", tier="T4", principles=[["sir"], ["resource_competition"]],
                  media=["sound", "image"], props=[{"type": "anti", "a": "sound", "b": "image"}],
                  ref={"laws": [_law("ep", "sir", beta=3.0, gamma=0.5, time_scale=3.0), _law("lv", "lotka_volterra", time_scale=8.0),
                                _law("eco", "resource_competition")],
                       "media": [_med("snd", "granular_audio", grain_rate_max=300), _med("img", "particle_video", spawn_max=40, life_frames=6)],
                       "routes": [["ep.infected", "eco.demand_a"], ["lv.prey", "eco.demand_b"], ["eco.share_a", "snd.density"],
                                  ["eco.share_b", "img.density"]]},
                  briefs=["번지는 감염과 생태 순환이 하나의 희소한 무대를 두고 다툰다: 감염은 소리를, 피식자는 영상을 원한다.",
                          "A spreading contagion and an ecological cycle fight over one scarce stage: the contagion wants sound, the prey want image."]))
    F.append(dict(fam="F16-wind-drives-resonance", tier="T4", principles=[["wind_rotor"], ["damped_oscillator"]],
                  media=["sound", "light"], props=[{"type": "pos", "a": "sound", "b": "light"}],
                  ref={"sources": [_src("w", "gusts", base=6.0, peak=12.0, smooth_s=0.6)],
                       "laws": [_law("rot", "wind_rotor", "physical"),
                                _law("pw", "linear_map", in_lo=0, in_hi=40, out_lo=0, out_hi=30),
                                _law("osc", "damped_oscillator", "physical", freq_hz=1.0, zeta=0.2),
                                _law("e", "linear_map", in_lo=0, in_hi=0.4, out_lo=0, out_hi=1)],
                       "media": [_med("snd", "modal_audio", rate_max=12.0), _med("lamp", "light")],
                       "routes": [["w.out", "rot.wind"], ["rot.power", "pw.in"], ["pw.out", "osc.force"], ["osc.energy", "e.in"],
                                  ["e.out", "snd.excite"], ["e.out", "lamp.intensity"]]},
                  briefs=["바람이 만든 전력이 공진체를 밀고, 공진 에너지가 종소리와 빛이 된다.",
                          "Wind power pushes a resonator; the resonator's energy rings bells and lights a lamp."]))
    return F


def build_cases(seed_base: int = 11):
    cases, refs = [], {}
    for fam in _families():
        for j, brief in enumerate(fam["briefs"]):
            cid = f"{fam['fam']}-v{j}"
            cases.append({"id": cid, "tier": fam["tier"], "family": fam["fam"], "brief": brief,
                          "principles": fam["principles"], "media": fam["media"], "props": fam["props"],
                          "seed": seed_base + j, "duration_s": 6.0})
            refs[cid] = fam["ref"]
    return cases, refs


# ------------------------------------------------------------------ locked storage
ROOT = Path(__file__).resolve().parent.parent / "evals" / "locked"
GRADER_FILES = [Path(__file__).resolve(), Path(__file__).resolve().parent / "compile.py",
                Path(__file__).resolve().parent / "laws.py", Path(__file__).resolve().parent / "world.py"]


def grader_hash():
    return sha256_obj([sha256_file(p) for p in GRADER_FILES])


def lock_v2(locked_by: str, root: Path = ROOT) -> dict:
    d = root / BENCH_NAME
    if (d / "LOCK.json").exists():
        raise ContractError(f"{BENCH_NAME} already locked")
    d.mkdir(parents=True)
    cases, refs = build_cases()
    (d / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases), "utf-8")
    (d / "references.json").write_text(json.dumps(refs, ensure_ascii=False, sort_keys=True, indent=0), "utf-8")
    lock = {"name": BENCH_NAME, "n": len(cases), "cases_sha256": sha256_file(d / "cases.jsonl"),
            "references_sha256": sha256_file(d / "references.json"), "grader_sha256": grader_hash(),
            "locked_by": locked_by, "human_review": "approved" if locked_by.startswith("human:") else "pending",
            "prereg": {"primary": "mean execution score over all cases", "ceiling_flag": 0.95,
                       "comparison": "family-cluster paired bootstrap 95% CI", "min_gain": 0.05}}
    (d / "LOCK.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False), "utf-8")
    return lock


def load_v2(root: Path = ROOT):
    d = root / BENCH_NAME
    lock = json.loads((d / "LOCK.json").read_text("utf-8"))
    if sha256_file(d / "cases.jsonl") != lock["cases_sha256"] or sha256_file(d / "references.json") != lock["references_sha256"]:
        raise ContractError("creative-bench-v2 data modified since lock")
    if grader_hash() != lock["grader_sha256"]:
        raise ContractError("creative-bench-v2 grader code modified since lock")
    cases = [json.loads(x) for x in (d / "cases.jsonl").read_text("utf-8").splitlines() if x]
    refs = json.loads((d / "references.json").read_text("utf-8"))
    return cases, refs, lock


def run(planner, cases) -> list[dict]:
    rows = []
    for c in cases:
        try:
            plan = planner(c["brief"])
        except Exception as e:  # noqa: BLE001 — planner failure is a scored failure, not a crash
            rows.append(dict(grade(c, None), error=f"planner: {type(e).__name__}: {e}"[:300]))
            continue
        rows.append(grade(c, copy.deepcopy(plan)))
    return rows
