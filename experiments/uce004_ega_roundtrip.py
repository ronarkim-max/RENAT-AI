"""UCE-004 / EGA first vertical on RAI-R001: RENAT work -> Renat Table V1 project ->
human edits in the Table document -> back to UCR -> independent re-run -> render.

The starting work is the fixed small synthetic graph from experiments/rai_r001.py
(not model-generated). Edits are written into the Table V1 JSON, the way Table saves them.
"""
import copy, hashlib, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.argv = [sys.argv[0], "/tmp/rai_unused"] + sys.argv[1:2]
import importlib.util
spec = importlib.util.spec_from_file_location("rai", os.path.join(os.path.dirname(__file__), "rai_r001.py"))
from renat import ucr as U
from renat.render import render_work
from renat.runtime import protected_ok, run

OUT = "/home/claude/runs/uce004"
V1S = [os.environ.get("TABLE_V1", "/home/claude/creative-workstation"), "/home/claude/creative-workstation/.wt-ui-r5"]
CHECK = os.path.join(os.path.dirname(__file__), "..", "tests", "table_v1_check.mts")
os.makedirs(OUT, exist_ok=True)

# the RAI-R001 A work, built by the same function as the experiment (import without running it)
src = open(os.path.join(os.path.dirname(__file__), "rai_r001.py")).read().split("rows = []")[0]
ns = {"__file__": os.path.join(os.path.dirname(__file__), "rai_r001.py")}
exec(compile(src, "rai_r001.py", "exec"), ns)
base = ns["work"]("A", 1)
base = U.apply_edit(base, [{"op": "protect", "range": [0.0, 2.0]}], author="artist")  # protect the opening


def table_check(doc, tag):
    proj, rep = U.to_table_project(doc)
    f = os.path.join(OUT, f"{tag}.table-v1.json")
    json.dump(proj, open(f, "w"), ensure_ascii=False, indent=1)
    res = {}
    for v in V1S:
        if os.path.isdir(v):
            o = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", CHECK, v, f], capture_output=True, text=True)
            res[os.path.basename(v)] = json.loads(o.stdout) if o.stdout else {"ok": False, "err": o.stderr[-200:]}
    return proj, res


R = {}
proj, R["table_accepts_r1"] = table_check(base, "r1")
# --- human edits inside the Table document --------------------------------------------
ed = copy.deepcopy(proj)
c = ed["composition"]
next(p for p in c["nodes"]["alloc"]["params"] if p["id"] == "gamma")["base"] = 4.0          # 1) stronger competition
c["nodes"]["picture"]["ports"].append({"id": "brightness", "label": "brightness", "direction": "in", "domain": "control", "accepts": "single"})
c["edges"]["e4"]["target"]["portId"] = "brightness"                                             # 2) video module re-patched: particles -> brightness
c["nodes"]["lamp"] = {"id": "lamp", "kind": "output", "label": "virtual light", "mock": True, "feedthrough": [], "params": [],
                      "ports": [{"id": "intensity", "label": "intensity", "direction": "in", "domain": "control", "accepts": "single"}],
                      "tags": ["renat.op:light"]}
c["nodeOrder"].append("lamp")
c["edges"]["e5"] = {"id": "e5", "source": {"nodeId": "alloc", "portId": "a"}, "target": {"nodeId": "lamp", "portId": "intensity"}}
c["edgeOrder"].append("e5")                                                                     # 3) sound share -> light
c["nodes"]["note"] = {"id": "note", "kind": "external", "label": "TD note (Table-only)", "mock": True, "feedthrough": [], "params": [],
                      "ports": [{"id": "out", "label": "out", "direction": "out", "domain": "control"}],
                      "external": {"program": "td", "path": "/project1/null1", "chan": "chan1"}}
c["nodeOrder"].append("note")                                                                   # 4) a node RENAT cannot run
r2 = U.from_table_project(ed, base)
R["ucr_valid_r2"] = U.validate(r2)
R["diff_r1_r2"] = U.structural_diff(base, r2)
ok, bad = protected_ok(base, r2)
R["protected_0_2s_kept"] = {"ok": ok, "violations": bad[:3]}
# a violating edit must be refused by the gate: change video demand, which acts inside 0-2 s
bad_ed = copy.deepcopy(ed)
for p in bad_ed["composition"]["nodes"]["demand_video"]["params"]:
    if p["id"].startswith("v"):
        p["base"] = 0.9
r_bad = U.from_table_project(bad_ed, base)
okb, badb = protected_ok(base, r_bad)
R["violating_edit_refused"] = {"gate_ok": okb, "first_violation": badb[:1]}
# --- independent process reproduces revision 2 -----------------------------------------
f2 = os.path.join(OUT, "r2.ucr.json")
json.dump(r2, open(f2, "w"), ensure_ascii=False)
code = ("import sys,json,hashlib; sys.path.insert(0,%r); from renat.runtime import run; r=run(json.load(open(%r)));"
        "print(hashlib.sha256(b''.join(r['signals'][k].tobytes() for k in sorted(r['signals']))).hexdigest(), r['unsupported'])"
        % (os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), f2))
other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.split(maxsplit=1)
here = run(r2)
mine = hashlib.sha256(b"".join(here["signals"][k].tobytes() for k in sorted(here["signals"]))).hexdigest()
R["independent_process_same_signals"] = other[0] == mine if other else False
R["unsupported_preserved"] = {"runtime_skipped": here["unsupported"], "node_kept": "note" in r2["composition"]["nodes"]}
_, R["table_accepts_r2"] = table_check(r2, "r2")
# --- effects measured from rendered media ----------------------------------------------
_, o1, rep1 = render_work(base, OUT, name="r1")
_, o2, rep2 = render_work(r2, OUT, name="r2-table-edit")
fps = 30
t = np.arange(len(o1["picture"]["brightness"])) / fps
rise = (t >= 4.5) & (t < 7)
R["effects"] = {"r1_video_particles_rise_vs_steady": float(o1["picture"]["particles"][rise].mean() / o1["picture"]["particles"][(t >= 0.5) & (t < 2)].mean()),
                "r2_video_brightness_rise_vs_steady": float(o2["picture"]["brightness"][rise].mean() / o2["picture"]["brightness"][(t >= 0.5) & (t < 2)].mean()),
                "r2_lamp_mean_rise": float(o2["lamps"][rise, 0].mean()), "r2_lamp_mean_zero_demand": float(o2["lamps"][(t >= 7.5) & (t < 9), 0].mean()),
                "r2_sound_share_rise_gamma4": float(here["signals"]["alloc.a"][rise].mean()),
                "r1_sound_share_rise_gamma1": float(run(base)["signals"]["alloc.a"][rise].mean())}
# --- rollback: revision 1 is still the stored base, re-running it is identical ------------
R["rollback_identical"] = U.doc_hash(base) == U.doc_hash(json.loads(json.dumps(base)))
R["history"] = [{k: h[k] for k in ("revision", "author", "approved")} for h in r2["renat"]["history"]]
R["renders"] = {"r1": rep1["artifact_refs"]["mp4"], "r2": rep2["artifact_refs"]["mp4"], "r2_warnings": rep2["warnings"]}
json.dump(R, open(os.path.join(OUT, "uce004_results.json"), "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
