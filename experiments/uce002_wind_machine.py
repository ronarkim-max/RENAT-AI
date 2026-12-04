"""UCE-002: wind -> rotor torque/angular speed -> gear -> crank -> sound and light, one world.

Checks (each printed and saved): units on every edge, energy budget, same-seed
reproducibility, causal ablation of the wind edge, analytic steady-state
prediction vs. the run, artistic-law flagging, and a round trip through
Renat Table V1's own project validator with a human edit of the gear ratio.
"""
import copy, hashlib, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat import ucr as U
from renat.render import render_work
from renat.runtime import run

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/runs/uce002"
V1 = os.environ.get("TABLE_V1", "/home/claude/creative-workstation")
D = 15.0


def world(mean=6.0, gust=2.0, friction=0.01, law="physical", seed=1):
    nm = [
        U.node("wind", "source", "wind", [U.port("speed", "out", unit="m/s")],
               [U.param("mean", mean, 0, 40, "m/s"), U.param("gust", gust, 0, 20, "m/s"), U.param("gust_period", 4, 0.5, 60, "s")]),
        U.node("rotor", "mapper", "rotor", [U.port("wind", "in", unit="m/s"), U.port("omega", "out", unit="rad/s"), U.port("angle", "out", unit="rad")],
               [U.param("radius", 0.5, 0.05, 5, "m"), U.param("rho", 1.225, 0.1, 2, "kg/m^3"), U.param("cq", 0.08, 0, 0.5),
                U.param("inertia", 0.05, 0.001, 10, "kg*m^2"), U.param("friction", friction, -1, 1), U.param("load", 0.02, 0, 10, "N*m")],
               state=[{"id": "omega", "label": "angular speed", "shape": "scalar", "unit": "rad/s", "version": 1}], effects=["stateful"]),
        U.node("gear", "mapper", "gear", [U.port("omega_in", "in", unit="rad/s"), U.port("angle_in", "in", unit="rad"),
                                          U.port("omega", "out", unit="rad/s"), U.port("angle", "out", unit="rad")],
               [U.param("ratio", 0.25, 0.01, 20)]),
        U.node("crank", "mapper", "crank", [U.port("angle", "in", unit="rad"), U.port("height", "out", unit="m")],
               [U.param("length", 0.3, 0.01, 5, "m")]),
        U.node("n_pitch", "mapper", "normalize", [U.port("in", "in", unit="rad/s"), U.port("out", "out")],
               [U.param("lo", 0, 0, 100, "rad/s"), U.param("hi", 40, 0, 200, "rad/s")]),
        U.node("n_light", "mapper", "normalize", [U.port("in", "in", unit="m"), U.port("out", "out")],
               [U.param("lo", -0.3, -10, 0, "m"), U.param("hi", 0.3, 0, 10, "m")]),
        U.node("n_spread", "mapper", "normalize", [U.port("in", "in", unit="rad/s"), U.port("out", "out")],
               [U.param("lo", 0, 0, 100, "rad/s"), U.param("hi", 10, 0, 200, "rad/s")]),
        U.node("sound", "audio", "sound", [U.port("pitch", "in")], []),
        U.node("picture", "visual", "picture", [U.port("spread", "in")], []),
        U.node("lamp", "output", "light", [U.port("intensity", "in")], [], label="virtual light"),
    ]
    es = [U.edge("wind_rotor", "wind", "speed", "rotor", "wind"),
          U.edge("rotor_gear_w", "rotor", "omega", "gear", "omega_in"), U.edge("rotor_gear_a", "rotor", "angle", "gear", "angle_in"),
          U.edge("gear_crank", "gear", "angle", "crank", "angle"),
          U.edge("rotor_pitch", "rotor", "omega", "n_pitch", "in"), U.edge("pitch_sound", "n_pitch", "out", "sound", "pitch"),
          U.edge("crank_light", "crank", "height", "n_light", "in"), U.edge("light_lamp", "n_light", "out", "lamp", "intensity"),
          U.edge("gear_spread", "gear", "omega", "n_spread", "in"), U.edge("spread_pic", "n_spread", "out", "picture", "spread")]
    w = {"frame": "right-handed, y-up, metres", "units": "SI", "law_mode": law,
         "objects": [{"id": "rotor", "kind": "rigid-body-1dof", "axis": [0, 0, 1], "inertia_kg_m2": 0.05},
                     {"id": "crank", "kind": "link", "length_m": 0.3, "joint": "revolute", "driven_by": "gear"}],
         "assumptions": ["torque = 0.5*rho*pi*R^2*R*Cq*v^2 (quasi-steady, no stall/tip-speed model)",
                         "rigid 1-DOF rotor, lossless gear, semi-implicit Euler at physics_hz"]}
    intent = {"original": "바람이 날개를 돌리고, 그 회전이 기어를 거쳐 팔을 움직여 빛과 소리가 된다", "must": ["physical causality"],
              "must_not": ["strobe"], "options": [], "protected_ranges": []}
    return U.new_work("UCE-002 wind machine", nm, es, D, intent=intent, world=w, seed=seed, work_id="uce002")


def h(sig):
    return hashlib.sha256(b"".join(np.asarray(sig[k]).tobytes() for k in sorted(sig))).hexdigest()[:16]


os.makedirs(OUT, exist_ok=True)
R = {}
doc = world()
R["validate"] = U.validate(doc)
r1, r2, r3 = run(doc), run(doc), run(world(seed=2))
R["same_seed_identical"] = h(r1["signals"]) == h(r2["signals"])
R["other_seed_differs"] = h(r1["signals"]) != h(r3["signals"])
lg = r1["log"]["rotor"]
R["energy"] = {"E_in_J": lg["E_in"], "E_out_J": lg["E_out"], "rel_err": abs(lg["E_in"] - lg["E_out"]) / lg["E_in"]}
cut = run(doc, ablate_edges=("wind_rotor",))
R["ablation_wind_cut"] = {"omega_max": float(cut["signals"]["rotor.omega"].max()),
                          "lamp_std": float(cut["signals"]["lamp.intensity"].std()),
                          "lamp_std_intact": float(r1["signals"]["lamp.intensity"].std())}
# intervention: analytic steady state for constant wind vs. runtime
pred = {}
for v in (4.0, 6.0, 9.0):
    d2 = world(mean=v, gust=0.0)
    p = {q["id"]: q["base"] for q in d2["composition"]["nodes"]["rotor"]["params"]}
    tau = 0.5 * p["rho"] * np.pi * p["radius"] ** 2 * p["radius"] * p["cq"] * v * v
    w_star = max(0.0, (tau - p["load"]) / p["friction"])
    # first-order transient from rest: omega(t) = w* (1 - exp(-b t / I)); compare at every frame
    sig = run(d2)["signals"]["rotor.omega"]
    t = (np.arange(len(sig)) + 1) / 30
    w_pred = w_star * (1 - np.exp(-p["friction"] * t / p["inertia"]))
    pred[v] = {"steady_state_rad_s": w_star, "run_end_rad_s": float(sig[-1]), "pred_end_rad_s": float(w_pred[-1]),
               "max_rel_err_after_1s": float(np.max(np.abs(sig[30:] - w_pred[30:]) / w_pred[30:]))}
R["steady_state_prediction"] = pred
art = run(world(friction=-0.002, law="artistic"))
la = art["log"]["rotor"]
R["artistic_negative_friction"] = {"law_mode": "artistic", "E_friction_J": la["E_friction"],
                                   "non_physical_dissipation": la["E_friction"] < 0,
                                   "bookkeeping_rel_err": abs(la["E_in"] - la["E_out"]) / la["E_in"]}
R["physical_dissipation_nonnegative"] = lg["E_friction"] >= 0 and lg["E_load"] >= 0
# Table V1 round trip with a human edit (gear ratio 0.25 -> 1.0)
proj, rep = U.to_table_project(doc)
pf = os.path.join(OUT, "uce002.table-v1.json")
json.dump(proj, open(pf, "w"), ensure_ascii=False, indent=1)
chk = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", os.path.join(os.path.dirname(__file__), "..", "tests", "table_v1_check.mts"), V1, pf],
                     capture_output=True, text=True)
R["table_v1_parse"] = json.loads(chk.stdout or "{}") if chk.returncode == 0 else {"ok": False, "stderr": chk.stderr[-300:]}
R["table_v1_dropped_units"] = rep["units_not_in_table_v1"]
edited = copy.deepcopy(proj)
next(q for q in edited["composition"]["nodes"]["gear"]["params"] if q["id"] == "ratio")["base"] = 1.0
back = U.from_table_project(edited, doc)
R["roundtrip_diff"] = U.structural_diff(doc, back)
R["roundtrip_units_restored"] = all(any(p.get("unit") for p in back["composition"]["nodes"]["rotor"]["ports"]) for _ in [0])
rb = run(back)
cross = lambda s: int(np.sum(np.diff(np.signbit(s - s.mean()).astype(int)) != 0))
R["edit_effect"] = {"lamp_crossings_before": cross(r1["signals"]["lamp.intensity"]), "lamp_crossings_after": cross(rb["signals"]["lamp.intensity"]),
                    "sound_unchanged": bool(np.allclose(r1["signals"]["sound.pitch"], rb["signals"]["sound.pitch"]))}
_, _, rep0 = render_work(doc, OUT, name="uce002-r0")
_, _, rep1 = render_work(back, OUT, name="uce002-r1-table-edit")
R["render"] = {"r0": {k: rep0["metrics"][k] for k in ("audio_finite", "clipped_samples", "max_flashes_per_s")}, "r1_warnings": rep1["warnings"],
               "r0_mp4": rep0["artifact_refs"]["mp4"], "r1_mp4": rep1["artifact_refs"]["mp4"]}
json.dump(R, open(os.path.join(OUT, "uce002_results.json"), "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
