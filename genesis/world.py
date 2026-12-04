"""Creative World executor — the model plans, this deterministic engine executes.

Graph semantics: IR nodes are evaluated in topological order over IR edges. Control signals run
at CONTROL_HZ; media nodes render real artifacts (WAV / PNG) and return observations. Law nodes
reference an IR law (with its source_domain and mode) and transform signals.

No model inference, file I/O happens only in `render_artifacts` (never inside synthesis loops).
"""
from __future__ import annotations

import struct
import wave
import zlib
from pathlib import Path
from typing import Callable

import numpy as np

from .ir import validate
from .util import ContractError, sha256_bytes

EXECUTOR_VERSION = "genesis.world/0.1"
CONTROL_HZ = 200

NodeFn = Callable[[dict, dict, "Ctx"], dict]
NODE_TYPES: dict[str, NodeFn] = {}
LAW_KINDS: dict[str, Callable[[dict, dict, "Ctx"], dict]] = {}


class Ctx:
    def __init__(self, doc: dict):
        clock = doc["world"]["clock"]
        self.doc = doc
        self.duration = float(clock["duration_s"])
        self.sr = int(clock["sample_rate"])
        self.fps = int(clock["frame_rate"])
        self.n = int(round(self.duration * CONTROL_HZ))
        self.t = np.arange(self.n) / CONTROL_HZ
        self.seed = int(doc["world"]["seed"])

    def rng(self, node_id: str) -> np.random.Generator:
        # per-node stream: independent of evaluation order and of other nodes
        sub = int.from_bytes(sha256_bytes(f"{self.seed}:{node_id}".encode())[:8].encode(), "little")
        return np.random.default_rng([self.seed, sub % (2**32)])


def node(name):
    def deco(fn):
        NODE_TYPES[name] = fn
        return fn
    return deco


def law(name):
    def deco(fn):
        LAW_KINDS[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------- signal sources
@node("signal")
def _signal(p, inp, ctx):
    t, shape = ctx.t, p.get("shape", "const")
    base, peak, t0 = float(p.get("base", 0.0)), float(p.get("peak", 1.0)), float(p.get("t0", 0.0))
    if shape == "const":
        y = np.full(ctx.n, base)
    elif shape == "zero":
        y = np.zeros(ctx.n)
    elif shape == "step":
        y = np.where(t >= t0, peak, base)
    elif shape == "ramp":
        y = base + (peak - base) * np.clip((t - t0) / max(ctx.duration - t0, 1e-9), 0, 1)
    elif shape == "sine":
        y = base + (peak - base) * 0.5 * (1 + np.sin(2 * np.pi * float(p.get("hz", 0.25)) * t))
    elif shape == "gusts":  # seeded wind gusts: smoothed noise around base
        r = ctx.rng(p.get("_id", "gusts")).standard_normal(ctx.n)
        k = int(CONTROL_HZ * float(p.get("smooth_s", 0.5)))
        y = base + (peak - base) * _smooth(r, k) / 3.0
    else:
        raise ContractError(f"unknown signal shape {shape!r}")
    return {"out": np.maximum(y, 0.0)}


def _smooth(x, k):
    if k <= 1:
        return x
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k, k), mode="edge"), ker, mode="same")[k:-k]


def _ema(x, tau):
    """Causal first-order smoothing (real-time safe: no look-ahead)."""
    if tau <= 0:
        return x
    a = 1.0 - np.exp(-1.0 / (CONTROL_HZ * tau))
    y = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc)
        y[i] = acc
    return y


@node("law")
def _law_node(p, inp, ctx):
    lid = p.get("law")
    if lid not in ctx.doc["laws"]:
        raise ContractError(f"law node references unknown law {lid!r}")
    lw = ctx.doc["laws"][lid]
    if lw["kind"] not in LAW_KINDS:
        raise ContractError(f"unknown law kind {lw['kind']!r}")
    return LAW_KINDS[lw["kind"]](lw["params"], inp, ctx)


# ---------------------------------------------------------------- laws
@law("resource_competition")
def _competition(p, inp, ctx):
    """Economics → media: scarce shared budget allocated in proportion to demand (RAI-R001 A)."""
    budget = float(p.get("budget", 1.0))
    da, db = inp["demand_a"], inp["demand_b"]
    total = da + db
    with np.errstate(divide="ignore", invalid="ignore"):
        sa = np.where(total > 0, budget * da / total, 0.0)
    sa = np.where(total > 0, sa * np.minimum(1.0, total / budget), 0.0)  # never allocate unused demand
    sb = np.where(total > 0, budget * np.minimum(1.0, total / budget) - sa, 0.0)
    tau = float(p.get("smoothing_s", 0.0))
    # causal EMA on both shares with the same coefficient keeps sum(shares) <= budget
    return {"share_a": _ema(sa, tau), "share_b": _ema(sb, tau)}


@law("fixed_budget")
def _fixed(p, inp, ctx):
    """RAI-R001 B: each medium capped by its own independent budget; no coupling."""
    half = float(p.get("budget", 1.0)) / 2
    return {"share_a": np.minimum(inp["demand_a"], half), "share_b": np.minimum(inp["demand_b"], half)}


@law("constant_playback")
def _const(p, inp, ctx):
    """RAI-R001 C: simultaneous playback, demand ignored."""
    v = float(p.get("level", 0.5))
    return {"share_a": np.full(ctx.n, v), "share_b": np.full(ctx.n, v)}


@law("wind_rotor")
def _wind_rotor(p, inp, ctx):
    """Physics (UCE-002): aerodynamic power → rotor speed → electrical power.

    P_wind = 0.5 ρ A v³; captured P = Cp·P_wind with Cp ≤ 16/27 (Betz) in physical mode.
    Rotor: I dω/dt = P/ω_eff − b·ω (semi-implicit Euler). Electrical P_e = η·b·ω².
    """
    rho, area = float(p.get("rho", 1.225)), float(p.get("area_m2", 0.5))
    cp = float(p.get("cp", 0.35))
    mode = p.get("_mode", "physical")
    if mode == "physical" and cp > 16 / 27:
        raise ContractError("physical mode: cp exceeds Betz limit 16/27")
    inertia, damping, eta = float(p.get("inertia", 0.05)), float(p.get("damping", 0.002)), float(p.get("eta", 0.8))
    v = inp["wind"]
    dt = 1.0 / CONTROL_HZ
    omega = np.zeros(ctx.n)
    w = 1.0
    p_wind = 0.5 * rho * area * v ** 3
    for i in range(ctx.n):
        torque = cp * p_wind[i] / max(w, 1.0)
        w = (w + dt * torque / inertia) / (1 + dt * damping / inertia)
        omega[i] = w
    p_mech_loss = damping * omega ** 2
    p_elec = eta * p_mech_loss
    return {"omega": omega, "power": p_elec, "p_wind": p_wind}


@law("linear_map")
def _linmap(p, inp, ctx):
    x = inp["in"]
    lo, hi = float(p.get("in_lo", 0)), float(p.get("in_hi", 1))
    out_lo, out_hi = float(p.get("out_lo", 0)), float(p.get("out_hi", 1))
    u = np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1)
    if p.get("curve") == "sqrt":
        u = np.sqrt(u)
    return {"out": out_lo + (out_hi - out_lo) * u}


# ---------------------------------------------------------------- media executors
def _upsample(x, n_out):
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)


@node("granular_audio")
def _granular(p, inp, ctx):
    dens = np.clip(inp["density"], 0, 1)
    rate_max = float(p.get("grain_rate_max", 80.0))
    gdur = float(p.get("grain_s", 0.03))
    f0 = float(p.get("freq", 440.0))
    rng = ctx.rng(p.get("_id", "granular"))
    lam = dens * rate_max / CONTROL_HZ  # expected grains per control step
    counts = rng.poisson(lam)
    n = int(ctx.duration * ctx.sr)
    out = np.zeros(n + int(gdur * ctx.sr) + 1)
    glen = int(gdur * ctx.sr)
    env = np.hanning(glen)
    tt = np.arange(glen) / ctx.sr
    onsets = []
    for i, c in enumerate(counts):
        for _ in range(int(c)):
            start = int((i + rng.random()) / CONTROL_HZ * ctx.sr)
            f = f0 * (2 ** (rng.normal(0, float(p.get("detune_oct", 0.15)))))
            out[start:start + glen] += env * np.sin(2 * np.pi * f * tt)
            onsets.append(start / ctx.sr)
    out = out[:n]
    peak = np.max(np.abs(out)) if out.size else 0
    if peak > 1:
        out = out / peak
    return {"audio": out.astype(np.float32), "_obs": {"grains": len(onsets),
            "grains_per_s": _rate_series(onsets, ctx.duration)}}


@node("tone_audio")
def _tone(p, inp, ctx):
    n = int(ctx.duration * ctx.sr)
    f = _upsample(inp["freq"], n)
    a = _upsample(np.clip(inp.get("amp", np.full(ctx.n, 0.5)), 0, 1), n)
    phase = 2 * np.pi * np.cumsum(f) / ctx.sr
    y = a * (0.7 * np.sin(phase) + 0.3 * np.sin(2 * phase))
    return {"audio": (0.8 * y).astype(np.float32),
            "_obs": {"freq_min": float(f.min()), "freq_max": float(f.max())}}


@node("particle_video")
def _particles(p, inp, ctx):
    W, H = int(p.get("width", 96)), int(p.get("height", 64))
    spawn_max = float(p.get("spawn_max", 12.0))
    life = int(p.get("life_frames", 18))
    rng = ctx.rng(p.get("_id", "particles"))
    nf = int(ctx.duration * ctx.fps)
    dens = _upsample(np.clip(inp["density"], 0, 1), nf)
    frames = np.zeros((nf, H, W), dtype=np.float32)
    parts = np.zeros((0, 5))  # x, y, vx, vy, age
    spawned = []
    for f in range(nf):
        k = rng.poisson(dens[f] * spawn_max)
        spawned.append(int(k))
        if k:
            new = np.column_stack([rng.uniform(0, W, k), np.full(k, H - 1.0), rng.normal(0, 0.4, k),
                                   rng.uniform(-2.5, -0.8, k), np.zeros(k)])
            parts = np.vstack([parts, new])
        parts[:, 0] += parts[:, 2]
        parts[:, 1] += parts[:, 3]
        parts[:, 4] += 1
        parts = parts[(parts[:, 4] < life) & (parts[:, 1] >= 0) & (parts[:, 0] >= 0) & (parts[:, 0] < W)]
        xi, yi = parts[:, 0].astype(int), parts[:, 1].astype(int)
        np.add.at(frames[f], (yi, xi), 1.0 - parts[:, 4] / life)
    frames = np.clip(frames, 0, 1)
    return {"frames": frames, "_obs": {"spawned_total": int(sum(spawned)), "spawn_per_frame": spawned}}


@node("light")
def _light(p, inp, ctx):
    intensity = np.clip(inp["intensity"], 0, 1)
    return {"light": intensity, "_obs": {"mean_intensity": float(intensity.mean()),
                                         "max_intensity": float(intensity.max())}}


def _rate_series(onsets, duration, bin_s=0.25):
    bins = np.arange(0, duration + bin_s, bin_s)
    h, _ = np.histogram(onsets, bins=bins)
    return (h / bin_s).tolist()


# ---------------------------------------------------------------- engine
def _topo(doc):
    deps = {nid: set() for nid in doc["nodes"]}
    for e in doc["edges"]:
        deps[e["to"].split(".")[0]].add(e["from"].split(".")[0])
    order, done = [], set()
    while deps:
        ready = sorted(n for n, d in deps.items() if d <= done)
        if not ready:
            raise ContractError("cycle in IR graph")
        for n in ready:
            order.append(n)
            done.add(n)
            del deps[n]
    return order


def execute(doc: dict) -> dict:
    """Run the work. Returns {outputs: {node.port: array}, observations: {node: obs}}."""
    validate(doc)
    ctx = Ctx(doc)
    outputs: dict[str, np.ndarray] = {}
    observations: dict[str, dict] = {}
    for nid in _topo(doc):
        nd = doc["nodes"][nid]
        if nd["type"] not in NODE_TYPES:
            raise ContractError(f"unknown node type {nd['type']!r}")
        inp = {}
        for e in doc["edges"]:
            if e["to"].split(".")[0] == nid:
                inp[e["to"].split(".", 1)[1]] = outputs[e["from"]]
        missing = [p for p in nd["ports"].get("in", []) if p not in inp and p != "amp"]
        if missing:
            raise ContractError(f"node {nid} missing inputs {missing}")
        params = dict(nd["params"], _id=nid)
        if nd["type"] == "law":
            lw = doc["laws"][params["law"]]
            lw = dict(lw, params=dict(lw["params"], _mode=lw["mode"]))
            doc_l = dict(doc, laws=dict(doc["laws"], **{params["law"]: lw}))
            ctx.doc = doc_l
        res = NODE_TYPES[nd["type"]](params, inp, ctx)
        ctx.doc = doc
        obs = res.pop("_obs", None)
        if obs is not None:
            observations[nid] = obs
        for port, val in res.items():
            outputs[f"{nid}.{port}"] = val
    return {"outputs": outputs, "observations": observations, "executor": EXECUTOR_VERSION}


# ---------------------------------------------------------------- artifact writers
def write_wav(path, audio: np.ndarray, sr: int) -> str:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if audio.ndim == 1 else audio.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return sha256_bytes(Path(path).read_bytes())


def write_png(path, img: np.ndarray) -> str:
    """Minimal grayscale/RGB PNG encoder (no external dependency)."""
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        color, rows = 0, a
    else:
        color, rows = 2, a.reshape(a.shape[0], -1)
    raw = b"".join(b"\x00" + r.tobytes() for r in rows)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    h, w = a.shape[0], a.shape[1]
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)
    return sha256_bytes(png)


def contact_sheet(frames: np.ndarray, cols: int = 8, every: int = 4) -> np.ndarray:
    sel = frames[::every]
    rows = int(np.ceil(len(sel) / cols))
    H, W = frames.shape[1:]
    sheet = np.zeros((rows * (H + 1), cols * (W + 1)))
    for i, fr in enumerate(sel):
        r, c = divmod(i, cols)
        sheet[r * (H + 1):r * (H + 1) + H, c * (W + 1):c * (W + 1) + W] = fr
    return sheet


def write_ply(path, pts: np.ndarray) -> str:
    head = f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    body = "".join(f"{x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in pts)
    Path(path).write_text(head + body)
    return sha256_bytes(Path(path).read_bytes())


def render_mp4(frames: np.ndarray, audio: np.ndarray | None, fps: int, sr: int, path, scale: int = 4) -> str | None:
    """Mux frames (+ audio) into an H.264 MP4 with ffmpeg. Returns sha256, or None if ffmpeg absent."""
    import shutil
    import subprocess
    import tempfile
    if not shutil.which("ffmpeg"):
        return None
    f8 = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    T, H, W = f8.shape
    with tempfile.TemporaryDirectory() as td:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-"]
        if audio is not None:
            wav = Path(td) / "a.wav"
            write_wav(wav, audio, sr)
            cmd += ["-i", str(wav), "-c:a", "aac", "-shortest"]
        cmd += ["-vf", f"scale={W*scale}:{H*scale}:flags=neighbor,format=yuv420p", "-c:v", "libx264",
                "-preset", "veryfast", "-bitexact", "-map_metadata", "-1", str(path)]
        subprocess.run(cmd, input=f8.tobytes(), check=True, timeout=300)
    return sha256_bytes(Path(path).read_bytes())


def render_artifacts(result: dict, doc: dict, out_dir: str | Path) -> dict:
    """Write media outputs; return {name: sha256}. Called after synthesis, never inside it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    sr = int(doc["world"]["clock"]["sample_rate"])
    for key, val in result["outputs"].items():
        nid, port = key.split(".", 1)
        safe = key.replace(".", "_")
        if port == "audio":
            hashes[f"{safe}.wav"] = write_wav(out_dir / f"{safe}.wav", val, sr)
        elif port == "frames":
            hashes[f"{safe}.png"] = write_png(out_dir / f"{safe}.png", contact_sheet(val))
        elif port == "points":
            hashes[f"{safe}.ply"] = write_ply(out_dir / f"{safe}.ply", val)
        elif port == "light":
            strip = np.tile(val[None, :: max(1, len(val) // 400)], (24, 1))
            hashes[f"{safe}.png"] = write_png(out_dir / f"{safe}.png", strip)
    return hashes


from . import laws as _laws  # noqa: E402,F401  (registers extended principles/media)
