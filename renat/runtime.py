"""Reference executor for UCR 0.2 (deterministic, offline, frame-stepped).

Control-domain nodes run once per video frame (clock.fps); physics nodes
sub-step at clock.physics_hz inside the frame. A `delay` node outputs its
input from the previous frame, which is what makes feedback executable.
The runtime observes; it never edits the work. Each op is a small pure
function of (inputs, params, state) -> (outputs, state), so Table can run the
same contract natively and compare results frame by frame.
"""
from __future__ import annotations

import math

import numpy as np

from .principles import simulate
from .ucr import validate

OPS = {}


def op(name):
    def reg(f):
        OPS[name] = f
        return f
    return reg


def P(node):
    return {p["id"]: p["base"] for p in node["params"]}


# ----------------------------------------------------------------- sources
@op("curve")
def op_curve(ctx, node, ins, st):
    """Piecewise-linear curve: params t0,v0,t1,v1,... (seconds, value)."""
    p = P(node)
    pts = sorted((p[k], p["v" + k[1:]]) for k in p if k.startswith("t") and "v" + k[1:] in p)
    xs, ys = zip(*pts)
    return {"out": float(np.interp(ctx["t"], xs, ys))}, st


@op("lfo")
def op_lfo(ctx, node, ins, st):
    p = P(node)
    return {"out": p["center"] + p["depth"] * math.sin(2 * math.pi * ctx["t"] / p["period"] + p["phase"])}, st


@op("principle")
def op_principle(ctx, node, ins, st):
    """A principle card simulated once for the whole work; outputs read the trace per frame."""
    if st is None:
        m = ctx["module"]
        params = {k: v for k, v in P(node).items() if k in m["principle_params"]}
        regime, metrics, trace = simulate(m["principle"], params, m.get("cond", {}), ctx["duration"])
        st = {"trace": trace, "regime": regime, "metrics": metrics}
        ctx["log"][node["id"]] = {"observed_regime": regime, **metrics}
    tr = st["trace"]
    i = min(int(ctx["frame"] * len(tr) / ctx["n_frames"]), len(tr) - 1)
    return {"a": float(np.clip(tr[i, 0], 0, 1)), "b": float(np.clip(tr[i, 1], 0, 1))}, st


# ------------------------------------------------------------- transforms
@op("map")
def op_map(ctx, node, ins, st):
    p = P(node)
    x = ins.get("in", 0.0)
    x = x if p.get("sign", 1) >= 0 else 1 - x
    return {"out": float(np.clip(p.get("offset", 0) + p.get("gain", 1) * x, p.get("lo", 0), p.get("hi", 1)))}, st


@op("normalize")
def op_normalize(ctx, node, ins, st):
    p = P(node)
    return {"out": float(np.clip((ins.get("in", 0.0) - p["lo"]) / (p["hi"] - p["lo"]), 0, 1))}, st


@op("gate")
def op_gate(ctx, node, ins, st):
    """Pass inside [t0, t1], rest value outside (protected/neutral range)."""
    p = P(node)
    inside = p["t0"] <= ctx["t"] <= p["t1"]
    return {"out": ins.get("in", p["rest"]) if inside else p["rest"]}, st


@op("alloc")
def op_alloc(ctx, node, ins, st):
    """Scarcity: one budget of 1 split by demand**gamma (RAI-R001)."""
    g = P(node)["gamma"]
    a, b = max(ins.get("demand_a", 0.0), 0) ** g, max(ins.get("demand_b", 0.0), 0) ** g
    tot = a + b
    sa = a / tot if tot > 0 else 0.5
    return {"a": sa, "b": 1 - sa}, st


@op("delay")
def op_delay(ctx, node, ins, st):
    prev = st if st is not None else P(node).get("init", 0.0)
    return {"out": prev}, ins.get("in", prev)


# ------------------------------------------------------- physical world (UCE-002)
@op("wind")
def op_wind(ctx, node, ins, st):
    """Wind speed [m/s]: mean + seeded gusts (sum of 3 sines with random phases)."""
    p = P(node)
    if st is None:
        rng = np.random.default_rng(int(ctx["seed"]) + 17)
        st = {"ph": rng.uniform(0, 2 * math.pi, 3)}
    g = sum(math.sin(2 * math.pi * ctx["t"] / (p["gust_period"] * k) + st["ph"][i]) / k
            for i, k in enumerate((1.0, 1.7, 2.9)))
    return {"speed": max(0.0, p["mean"] + p["gust"] * g / 1.9)}, st


@op("rotor")
def op_rotor(ctx, node, ins, st):
    """Wind rotor as a 1-DOF rigid body.  tau_aero = 0.5*rho*A*R*Cq*v^2  [N*m]
    I*domega/dt = tau_aero - b*omega - tau_load.  Semi-implicit Euler at physics_hz.
    Logs an energy budget: work in = kinetic energy change + friction + load losses."""
    p = P(node)
    I, b, load, R, cq, rho = p["inertia"], p["friction"], p["load"], p["radius"], p["cq"], p["rho"]
    A = math.pi * R * R
    v = ins.get("wind", 0.0)
    st = st or {"w": 0.0, "theta": 0.0, "E_in": 0.0, "E_fric": 0.0, "E_load": 0.0}
    sub = ctx["substeps"]
    dt = 1.0 / ctx["physics_hz"]
    for _ in range(sub):
        tau = 0.5 * rho * A * R * cq * v * v
        w = st["w"]
        tl = load if w > 1e-9 else min(load, tau)  # static load cannot drive the rotor backwards
        w_new = max(0.0, w + dt * (tau - b * w - tl) / I)
        wm = 0.5 * (w + w_new)
        st["E_in"] += tau * wm * dt
        st["E_fric"] += b * wm * wm * dt
        st["E_load"] += tl * wm * dt
        st["w"] = w_new
        st["theta"] += wm * dt
    ke = 0.5 * I * st["w"] ** 2
    ctx["log"].setdefault(node["id"], {})
    ctx["log"][node["id"]].update({"E_in": st["E_in"], "E_out": ke + st["E_fric"] + st["E_load"], "KE": ke,
                                   "E_friction": st["E_fric"], "E_load": st["E_load"]})
    return {"omega": st["w"], "angle": st["theta"]}, st


@op("gear")
def op_gear(ctx, node, ins, st):
    r = P(node)["ratio"]
    return {"omega": ins.get("omega_in", 0.0) * r, "angle": ins.get("angle_in", 0.0) * r}, st


@op("crank")
def op_crank(ctx, node, ins, st):
    """Crank arm of length L on the driven shaft: tip height [m] = L*sin(angle)."""
    L = P(node)["length"]
    return {"height": L * math.sin(ins.get("angle", 0.0))}, st


# ---------------------------------------------------------------- outputs
@op("sound")
def op_sound(ctx, node, ins, st):
    return {k: ins[k] for k in ins}, st


@op("picture")
def op_picture(ctx, node, ins, st):
    return {k: ins[k] for k in ins}, st


@op("light")
def op_light(ctx, node, ins, st):
    """A virtual light fixture (0..1 intensity). Simulation only; no device output."""
    return {"intensity": float(np.clip(ins.get("intensity", 0.0), 0, 1))}, st


def topo_order(comp):
    nodes = comp["nodes"]
    deps = {n: set() for n in nodes}
    for e in comp["edges"].values():
        s, t = e["source"]["nodeId"], e["target"]["nodeId"]
        if nodes[s]["kind"] != "delay":
            deps[t].add(s)
    order, seen = [], set()

    def visit(u, stack=()):
        if u in seen:
            return
        if u in stack:
            raise ValueError("zero-delay cycle")
        for v in sorted(deps[u]):
            visit(v, stack + (u,))
        seen.add(u)
        order.append(u)
    for u in comp["nodeOrder"]:
        visit(u)
    return order


def run(doc, ablate_edges=()):
    """Execute a work. Returns {signals: {"node.port": array[n_frames]}, log, n_frames, fps}.
    ablate_edges: edge ids treated as cut (for causal tests)."""
    problems = validate(doc)
    if problems:
        raise ValueError(f"UCR not runnable: {problems[:5]}")
    comp, ren = doc["composition"], doc["renat"]
    clk = ren["clock"]
    fps, phz = clk["fps"], clk["physics_hz"]
    duration = clk["duration_ticks"] / clk["ticks_per_s"]
    n = int(round(duration * fps))
    order = topo_order(comp)
    inputs_of = {}
    for eid, e in comp["edges"].items():
        if eid in ablate_edges:
            continue
        inputs_of.setdefault(e["target"]["nodeId"], []).append(e)
    states = {nid: None for nid in comp["nodes"]}
    cur = {}
    sig = {}
    log = {}
    unsupported = set()
    for f in range(n):
        ctx = {"t": f / fps, "frame": f, "n_frames": n, "fps": fps, "physics_hz": phz,
               "substeps": max(1, phz // fps), "duration": duration, "seed": ren["seed"], "log": log}
        for nid in order:
            nd = comp["nodes"][nid]
            ins = {}
            for e in inputs_of.get(nid, []):
                key = (e["source"]["nodeId"], e["source"]["portId"])
                if key in cur:
                    ins[e["target"]["portId"]] = ins.get(e["target"]["portId"], 0.0) + cur[key] if e["target"]["portId"] in ins else cur[key]
            ctx["module"] = ren["modules"][nid]
            fn = OPS.get(ren["modules"][nid]["op"])
            if fn is None:  # Table-native or unknown op: keep it in the work, do not execute or invent outputs
                unsupported.add(nid)
                continue
            outs, states[nid] = fn(ctx, nd, ins, states[nid])
            for k, v in outs.items():
                cur[(nid, k)] = v
                sig.setdefault(f"{nid}.{k}", np.zeros(n))[f] = v
    return {"signals": sig, "log": log, "n_frames": n, "fps": fps, "duration": duration, "unsupported": sorted(unsupported)}


def protected_ok(before, after, tol=1e-9):
    """Revision gate: every signal present in both runs must be unchanged inside each protected range
    of the *before* work. Returns (ok, list of (signal, range, max_abs_change))."""
    ra, rb = run(before), run(after)
    fps = ra["fps"]
    bad = []
    for t0, t1 in before["renat"]["intent"].get("protected_ranges", []):
        i0, i1 = int(t0 * fps), int(t1 * fps) + 1
        for k in sorted(set(ra["signals"]) & set(rb["signals"])):
            d = float(abs(ra["signals"][k][i0:i1] - rb["signals"][k][i0:i1]).max(initial=0.0))
            if d > tol:
                bad.append((k, [t0, t1], d))
    return not bad, bad
