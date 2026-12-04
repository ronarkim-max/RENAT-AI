"""Creative World extension: more scientific principles and media executors.

Registers into the single NODE_TYPES / LAW_KINDS registry of genesis.world (no second engine).
LAW_SPECS / MEDIA_SPECS describe ports so a plan can be compiled into IR (genesis.compile).
Each principle keeps its real mechanism (equation) — artistic mode may push parameters past
physical/biological plausibility but never silently: plausibility checks run in physical mode.
"""
from __future__ import annotations

import numpy as np

from .util import ContractError
from .world import CONTROL_HZ, _upsample, law, node

# ---------------------------------------------------------------- port specs (compiler contract)
LAW_SPECS = {
    "resource_competition": {"domain": "economics/scarcity", "in": ["demand_a", "demand_b"], "out": ["share_a", "share_b"],
                             "params": {"budget": 1.0, "smoothing_s": 0.1}},
    "fixed_budget": {"domain": "economics/fixed-allocation", "in": ["demand_a", "demand_b"], "out": ["share_a", "share_b"],
                     "params": {"budget": 1.0}},
    "constant_playback": {"domain": "none/baseline", "in": [], "out": ["share_a", "share_b"], "params": {"level": 0.5}},
    "wind_rotor": {"domain": "physics/aerodynamics", "in": ["wind"], "out": ["omega", "power", "p_wind"],
                   "params": {"rho": 1.225, "area_m2": 0.5, "cp": 0.35, "inertia": 0.05, "damping": 0.002, "eta": 0.8}},
    "linear_map": {"domain": "mapping", "in": ["in"], "out": ["out"],
                   "params": {"in_lo": 0, "in_hi": 1, "out_lo": 0, "out_hi": 1}},
    "lotka_volterra": {"domain": "ecology/predator-prey", "in": [], "out": ["prey", "predator"],
                       "params": {"alpha": 1.1, "beta": 0.4, "delta": 0.1, "gamma": 0.4, "x0": 10.0, "y0": 10.0,
                                  "time_scale": 2.0}},
    "sir": {"domain": "epidemiology/contagion", "in": ["contact"], "out": ["infected", "recovered", "susceptible"],
            "params": {"beta": 2.5, "gamma": 0.5, "i0": 0.01, "time_scale": 2.0}},
    "kuramoto": {"domain": "physics/synchronization", "in": ["coupling"], "out": ["order", "phases"],
                 "params": {"n": 12, "freq_mean_hz": 1.5, "freq_spread_hz": 0.3, "k_scale": 4.0}},
    "gray_scott": {"domain": "chemistry/reaction-diffusion", "in": ["feed"], "out": ["field", "coverage"],
                   "params": {"size": 64, "Du": 0.16, "Dv": 0.08, "k": 0.062, "steps_per_frame": 12}},
    "damped_oscillator": {"domain": "mechanics/resonance", "in": ["force"], "out": ["position", "energy"],
                          "params": {"freq_hz": 2.0, "zeta": 0.05}},
}
MEDIA_SPECS = {
    "granular_audio": {"in": ["density"], "out": ["audio"], "kind": "sound"},
    "tone_audio": {"in": ["freq"], "out": ["audio"], "kind": "sound"},
    "modal_audio": {"in": ["excite"], "out": ["audio"], "kind": "sound"},
    "pulse_audio": {"in": ["phases"], "out": ["audio"], "kind": "sound"},
    "particle_video": {"in": ["density"], "out": ["frames"], "kind": "image"},
    "field_video": {"in": ["field"], "out": ["frames"], "kind": "image"},
    "light": {"in": ["intensity"], "out": ["light"], "kind": "light"},
    "pointcloud": {"in": ["phases"], "out": ["points"], "kind": "space"},
    "stereo_pan": {"in": ["audio", "pan"], "out": ["audio"], "kind": "sound"},
}
SOURCE_SHAPES = ("const", "zero", "step", "ramp", "sine", "gusts", "sensor")


def _norm(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(x)


def _rk4(f, y0, n, dt):
    y = np.array(y0, float)
    out = np.empty((n, len(y)))
    for i in range(n):
        out[i] = y
        k1 = f(y)
        k2 = f(y + dt / 2 * k1)
        k3 = f(y + dt / 2 * k2)
        k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


# ---------------------------------------------------------------- principles
@law("lotka_volterra")
def _lv(p, inp, ctx):
    a, b, d, g = (float(p[k]) for k in ("alpha", "beta", "delta", "gamma"))
    if p.get("_mode") == "physical" and min(a, b, d, g) <= 0:
        raise ContractError("physical mode: Lotka-Volterra rates must be > 0")
    dt = float(p.get("time_scale", 2.0)) / CONTROL_HZ
    traj = _rk4(lambda y: np.array([a * y[0] - b * y[0] * y[1], d * y[0] * y[1] - g * y[1]]),
                [p["x0"], p["y0"]], ctx.n, dt)
    traj = np.maximum(traj, 0)
    return {"prey": _norm(traj[:, 0]), "predator": _norm(traj[:, 1])}


@law("sir")
def _sir(p, inp, ctx):
    beta0, gam = float(p["beta"]), float(p["gamma"])
    contact = np.clip(inp.get("contact", np.ones(ctx.n)), 0, None)
    dt = float(p.get("time_scale", 2.0)) / CONTROL_HZ
    s, i, r = 1.0 - float(p["i0"]), float(p["i0"]), 0.0
    S, I, R = np.empty(ctx.n), np.empty(ctx.n), np.empty(ctx.n)
    for t in range(ctx.n):
        S[t], I[t], R[t] = s, i, r
        inf = beta0 * contact[t] * s * i * dt
        rec = gam * i * dt
        s, i, r = s - inf, i + inf - rec, r + rec
    if p.get("_mode") == "physical" and not np.allclose(S + I + R, 1.0, atol=1e-9):
        raise ContractError("SIR population not conserved")
    return {"infected": I / max(I.max(), 1e-12), "recovered": R, "susceptible": S}


@law("kuramoto")
def _kuramoto(p, inp, ctx):
    n = int(p["n"])
    rng = ctx.rng("kuramoto-freqs")
    w = 2 * np.pi * (float(p["freq_mean_hz"]) + float(p["freq_spread_hz"]) * rng.standard_normal(n))
    th = rng.uniform(0, 2 * np.pi, n)
    K = np.clip(inp.get("coupling", np.zeros(ctx.n)), 0, None) * float(p["k_scale"])
    dt = 1 / CONTROL_HZ
    phases, order = np.empty((ctx.n, n)), np.empty(ctx.n)
    for t in range(ctx.n):
        z = np.exp(1j * th).mean()
        order[t] = abs(z)
        phases[t] = th
        th = th + dt * (w + K[t] * abs(z) * np.sin(np.angle(z) - th))
    return {"order": order, "phases": np.mod(phases, 2 * np.pi)}


@law("gray_scott")
def _gray_scott(p, inp, ctx):
    N = int(p["size"])
    Du, Dv, k = float(p["Du"]), float(p["Dv"]), float(p["k"])
    feed = np.clip(inp.get("feed", np.full(ctx.n, 0.035)), 0.0, 0.1)
    nf = int(ctx.duration * ctx.fps)
    feed_f = _upsample(feed, nf)
    rng = ctx.rng("gray-scott-seed")
    U, V = np.ones((N, N)), np.zeros((N, N))
    for _ in range(6):
        cx, cy = rng.integers(8, N - 8, 2)
        U[cy - 3:cy + 3, cx - 3:cx + 3], V[cy - 3:cy + 3, cx - 3:cx + 3] = 0.5, 0.25
    frames = np.empty((nf, N, N), np.float32)
    for f in range(nf):
        F = feed_f[f]
        for _ in range(int(p["steps_per_frame"])):
            lapU = np.roll(U, 1, 0) + np.roll(U, -1, 0) + np.roll(U, 1, 1) + np.roll(U, -1, 1) - 4 * U
            lapV = np.roll(V, 1, 0) + np.roll(V, -1, 0) + np.roll(V, 1, 1) + np.roll(V, -1, 1) - 4 * V
            uvv = U * V * V
            U += Du * lapU - uvv + F * (1 - U)
            V += Dv * lapV + uvv - (F + k) * V
        frames[f] = V
    if not np.all(np.isfinite(frames)):
        raise ContractError("gray_scott diverged")
    cov = (frames > 0.15).mean(axis=(1, 2))
    return {"field": _norm(frames).astype(np.float32), "coverage": _upsample(cov, ctx.n)}


@law("damped_oscillator")
def _osc(p, inp, ctx):
    w0 = 2 * np.pi * float(p["freq_hz"])
    z = float(p["zeta"])
    if p.get("_mode") == "physical" and z < 0:
        raise ContractError("physical mode: negative damping creates energy")
    force = inp.get("force", np.zeros(ctx.n))
    dt = 1 / CONTROL_HZ
    x, v = 0.0, 0.0
    X, E = np.empty(ctx.n), np.empty(ctx.n)
    for t in range(ctx.n):  # semi-implicit Euler (symplectic for z=0)
        v += dt * (force[t] - 2 * z * w0 * v - w0 * w0 * x)
        x += dt * v
        X[t], E[t] = x, 0.5 * v * v + 0.5 * w0 * w0 * x * x
    return {"position": X, "energy": E}


# ---------------------------------------------------------------- media
@node("modal_audio")
def _modal(p, inp, ctx):
    """Struck resonator bank: strikes ~ Poisson(excite); modes are inharmonic partials."""
    ex = np.clip(inp["excite"], 0, 1)
    rng = ctx.rng(p.get("_id", "modal"))
    base = float(p.get("freq", 196.0))
    ratios = np.array(p.get("ratios", [1.0, 2.76, 5.40, 8.93]))  # free-free bar partials
    decay = float(p.get("decay_s", 0.8))
    n = int(ctx.duration * ctx.sr)
    L = int(decay * 4 * ctx.sr)
    tt = np.arange(L) / ctx.sr
    imp = sum(np.exp(-tt * (1 + i) / decay) * np.sin(2 * np.pi * base * r * tt) / (1 + i)
              for i, r in enumerate(ratios))
    out = np.zeros(n + L)
    hits = 0
    for i, c in enumerate(rng.poisson(ex * float(p.get("rate_max", 6.0)) / CONTROL_HZ)):
        for _ in range(int(c)):
            s = int((i + rng.random()) / CONTROL_HZ * ctx.sr)
            out[s:s + L] += imp * (0.5 + 0.5 * rng.random())
            hits += 1
    out = out[:n]
    pk = np.max(np.abs(out)) if hits else 1
    return {"audio": (out / max(pk, 1)).astype(np.float32), "_obs": {"strikes": hits}}


@node("pulse_audio")
def _pulse(p, inp, ctx):
    """Each oscillator clicks when its phase wraps; pitch per oscillator (rhythm from synchrony)."""
    ph = inp["phases"]
    n = int(ctx.duration * ctx.sr)
    out = np.zeros(n + 2000)
    clicks = 0
    L = int(0.04 * ctx.sr)
    tt = np.arange(L) / ctx.sr
    onsets = []
    for j in range(ph.shape[1]):
        wraps = np.where(np.diff(ph[:, j]) < -np.pi)[0]
        f = float(p.get("freq", 220.0)) * 2 ** (j / ph.shape[1])
        click = np.exp(-tt * 60) * np.sin(2 * np.pi * f * tt)
        for w in wraps:
            s = int(w / CONTROL_HZ * ctx.sr)
            out[s:s + L] += click
            clicks += 1
            onsets.append(w / CONTROL_HZ)
    out = out[:n] / max(1.0, ph.shape[1] / 3)
    return {"audio": np.clip(out, -1, 1).astype(np.float32), "_obs": {"clicks": clicks, "onsets": sorted(onsets)}}


@node("field_video")
def _field(p, inp, ctx):
    fr = np.clip(inp["field"], 0, 1)
    return {"frames": fr.astype(np.float32), "_obs": {"mean_level": float(fr.mean()),
            "temporal_change": float(np.abs(np.diff(fr, axis=0)).mean()) if len(fr) > 1 else 0.0}}


@node("pointcloud")
def _points(p, inp, ctx):
    """3D sculpture: oscillators on a ring, height = time — a helix bundle whose twist shows sync."""
    ph = inp["phases"][:: max(1, CONTROL_HZ // 20)]
    T, N = ph.shape
    z = np.repeat(np.linspace(0, float(p.get("height_m", 1.0)), T)[:, None], N, 1)
    rad = float(p.get("radius_m", 0.3))
    pts = np.stack([rad * np.cos(ph), rad * np.sin(ph), z], -1).reshape(-1, 3)
    return {"points": pts, "_obs": {"n_points": int(len(pts))}}


@node("stereo_pan")
def _pan(p, inp, ctx):
    a = inp["audio"]
    pan = np.clip(_upsample(inp["pan"], len(a)), 0, 1)  # 0 left … 1 right, equal power
    return {"audio": np.stack([a * np.cos(pan * np.pi / 2), a * np.sin(pan * np.pi / 2)], 1).astype(np.float32)}


@node("sensor")
def _sensor(p, inp, ctx):
    """Replay a recorded sensor series (asset values inline, hash checked by IR assets)."""
    vals = np.asarray(p.get("values", []), float)
    if vals.size < 2:
        raise ContractError("sensor needs >= 2 samples")
    return {"out": np.interp(np.linspace(0, len(vals) - 1, ctx.n), np.arange(len(vals)), vals)}
