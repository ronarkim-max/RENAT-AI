"""Vertical creative tasks built on the shared IR: RAI-R001 (economics → sound/image) and
UCE-002 (wind → machine → sound/light). Each builder returns an IR document; each metric
function reads only executor observations/outputs (prediction vs execution kept separate).
"""
from __future__ import annotations

import numpy as np

from .ir import new_work
from .world import CONTROL_HZ

# ------------------------------------------------------------------ RAI-R001
CONDITIONS = {"A": "resource_competition", "B": "fixed_budget", "C": "constant_playback"}
SCENARIOS = {
    # demand_a (audio) fixed; demand_b (video) is the manipulated variable
    "video_ramp": ({"shape": "const", "base": 0.5}, {"shape": "ramp", "base": 0.0, "peak": 1.5, "t0": 0.5}),
    "video_step": ({"shape": "const", "base": 0.5}, {"shape": "step", "base": 0.2, "peak": 1.5, "t0": 2.0}),
    "zero": ({"shape": "zero"}, {"shape": "zero"}),
    "tie": ({"shape": "const", "base": 0.5}, {"shape": "const", "base": 0.5}),
    "monopoly": ({"shape": "const", "base": 1.0}, {"shape": "zero"}),
}


def build_rai(condition: str, scenario: str, seed: int = 7, smoothing_s: float = 0.1,
              intent: str = "경제학의 희소성과 경쟁을 소리·영상 공유 예산으로 옮긴다") -> dict:
    da, db = SCENARIOS[scenario]
    doc = new_work(f"rai-r001-{condition}-{scenario}", intent, seed=seed, duration_s=4.0)
    kind = CONDITIONS[condition]
    doc["laws"]["alloc"] = {"kind": kind, "mode": "artistic", "source_domain": "economics/scarcity",
                            "params": {"budget": 1.0, "smoothing_s": smoothing_s, "level": 0.5},
                            "invariant": "sum(shares) <= budget"}
    doc["nodes"] = {
        "demand_a": {"type": "signal", "params": da, "ports": {"in": [], "out": ["out"]}},
        "demand_b": {"type": "signal", "params": db, "ports": {"in": [], "out": ["out"]}},
        "alloc": {"type": "law", "params": {"law": "alloc"},
                  "ports": {"in": ["demand_a", "demand_b"], "out": ["share_a", "share_b"]}},
        "audio": {"type": "granular_audio", "params": {"grain_rate_max": 80, "freq": 330},
                  "ports": {"in": ["density"], "out": ["audio"]}},
        "video": {"type": "particle_video", "params": {"spawn_max": 12},
                  "ports": {"in": ["density"], "out": ["frames"]}},
    }
    doc["edges"] = [
        {"from": "demand_a.out", "to": "alloc.demand_a"}, {"from": "demand_b.out", "to": "alloc.demand_b"},
        {"from": "alloc.share_a", "to": "audio.density"}, {"from": "alloc.share_b", "to": "video.density"},
    ]
    doc["protected"] = ["intent.text"]
    return doc


def rai_metrics(res: dict, scenario: str) -> dict:
    o = res["outputs"]
    sa, sb = o["alloc.share_a"], o["alloc.share_b"]
    db = o["demand_b.out"]
    n = len(sa)
    q = n // 4
    g = np.array(res["observations"]["audio"]["grains_per_s"][:-1])
    gq = max(len(g) // 4, 1)
    spawn = np.array(res["observations"]["video"]["spawn_per_frame"], float)
    sq = max(len(spawn) // 4, 1)
    m = {
        "max_share_sum": float(np.max(sa + sb)),
        "share_a_delta": float(sa[-q:].mean() - sa[:q].mean()),
        "audio_grains_per_s_first_q": float(g[:gq].mean()),
        "audio_grains_per_s_last_q": float(g[-gq:].mean()),
        "video_spawn_first_q": float(spawn[:sq].mean()),
        "video_spawn_last_q": float(spawn[-sq:].mean()),
        "corr_demand_b_share_a": _corr(db, sa),
    }
    if scenario == "video_step":
        t0 = int(2.0 * CONTROL_HZ)
        before, after = sa[t0 - 1], sa[-1]
        if abs(after - before) > 1e-9:
            frac = (sa[t0:] - before) / (after - before)
            idx = int(np.argmax(frac >= 0.9))
            m["response_latency_s"] = idx / CONTROL_HZ
        else:
            m["response_latency_s"] = None
    return m


def _corr(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


# ------------------------------------------------------------------ UCE-002
def build_uce002(seed: int = 3, cp: float = 0.35, mode: str = "physical") -> dict:
    doc = new_work("uce-002-wind-machine", "바람이 기계를 돌리고, 기계의 회전이 소리와 빛이 된다",
                   seed=seed, duration_s=6.0)
    doc["world"]["units"].update({"wind": "m/s", "omega": "rad/s", "power": "W"})
    doc["laws"]["rotor"] = {"kind": "wind_rotor", "mode": mode, "source_domain": "physics/aerodynamics",
                            "params": {"rho": 1.225, "area_m2": 0.5, "cp": cp, "inertia": 0.05,
                                       "damping": 0.002, "eta": 0.8}}
    doc["laws"]["pitch"] = {"kind": "linear_map", "mode": "artistic", "source_domain": "acoustics/blade-pass",
                            "params": {"in_lo": 0, "in_hi": 120, "out_lo": 110, "out_hi": 880}}
    doc["laws"]["glow"] = {"kind": "linear_map", "mode": "artistic", "source_domain": "optics/perceived-brightness",
                           "params": {"in_lo": 0, "in_hi": 40, "out_lo": 0, "out_hi": 1, "curve": "sqrt"}}
    doc["nodes"] = {
        "wind": {"type": "signal", "params": {"shape": "gusts", "base": 6.0, "peak": 12.0, "smooth_s": 0.6},
                 "ports": {"in": [], "out": ["out"]}},
        "rotor": {"type": "law", "params": {"law": "rotor"}, "ports": {"in": ["wind"], "out": ["omega", "power", "p_wind"]}},
        "pitch": {"type": "law", "params": {"law": "pitch"}, "ports": {"in": ["in"], "out": ["out"]}},
        "glow": {"type": "law", "params": {"law": "glow"}, "ports": {"in": ["in"], "out": ["out"]}},
        "voice": {"type": "tone_audio", "params": {}, "ports": {"in": ["freq"], "out": ["audio"]}},
        "lamp": {"type": "light", "params": {}, "ports": {"in": ["intensity"], "out": ["light"]}},
    }
    doc["edges"] = [
        {"from": "wind.out", "to": "rotor.wind"}, {"from": "rotor.omega", "to": "pitch.in"},
        {"from": "rotor.power", "to": "glow.in"}, {"from": "pitch.out", "to": "voice.freq"},
        {"from": "glow.out", "to": "lamp.intensity"},
    ]
    return doc


def uce002_metrics(res: dict) -> dict:
    o = res["outputs"]
    dt = 1 / CONTROL_HZ
    e_wind = float(np.sum(o["rotor.p_wind"]) * dt)
    e_elec = float(np.sum(o["rotor.power"]) * dt)
    lag = _lag_corr(o["wind.out"], o["rotor.omega"])
    return {"energy_wind_J": e_wind, "energy_electric_J": e_elec, "efficiency": e_elec / e_wind,
            "betz_limit": 16 / 27, "omega_max": float(o["rotor.omega"].max()),
            "wind_to_omega_best_lag_s": lag[0], "wind_to_omega_corr": lag[1],
            "light_mean": res["observations"]["lamp"]["mean_intensity"]}


def _lag_corr(x, y, max_lag_s=2.0):
    best = (0.0, -1.0)
    for lag in range(0, int(max_lag_s * CONTROL_HZ)):
        c = _corr(x[: len(x) - lag], y[lag:])
        if c > best[1]:
            best = (lag / CONTROL_HZ, c)
    return best
