"""UCR 0.2 contract tests (no model). If a Renat Table V1 checkout is present
(TABLE_V1 or ../creative-workstation), its own parser must accept our exports."""
import copy, json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat import ucr as U
from renat.render import plan_work
from renat.runtime import protected_ok, run

PLAN = {"principle": "kuramoto", "regime": "sync", "params": {"K": 4.0}, "lead": "sound", "sign": "-", "sound": "density",
        "video": "brightness", "avoid": [], "range": [2.0, 8.0]}
V1 = os.environ.get("TABLE_V1", os.path.join(os.path.dirname(__file__), "..", "..", "creative-workstation"))


def chain(*specs):
    nm = [U.node(n, "mapper", op, [U.port("in", "in", unit=u_in), U.port("out", "out", unit=u_out)], [U.param("gain", 1, 0, 2)])
          for n, op, u_in, u_out in specs]
    return nm


def run_all():
    ok = []
    doc = plan_work(PLAN, {"w": 1.0}, 10.0)
    ok.append(("plan work valid", U.validate(doc) == []))
    r = run(doc)
    ok.append(("follower is one frame behind and inverted", abs(r["signals"]["couple.out"][41] - (1 - r["signals"]["principle.a"][40])) < 1e-12))
    ok.append(("outside range rests at 0.5", r["signals"]["picture.brightness"][10] == 0.5))
    # duplicate port id (Table V1 rule)
    n, m = U.node("x", "mapper", "map", [U.port("v", "in"), U.port("v", "out")], [])
    d = U.new_work("t", [n and (n, m)], [], 1.0)
    ok.append(("duplicate port id rejected", any(c == "duplicate-port-id" for c, _ in U.validate(d))))
    # zero-delay cycle rejected; a delay node makes it runnable
    a, b = chain(("a", "map", None, None), ("b", "map", None, None))
    cyc = U.new_work("c", [a, b], [U.edge("e1", "a", "out", "b", "in"), U.edge("e2", "b", "out", "a", "in")], 1.0)
    ok.append(("zero-delay cycle rejected", any(c == "zero-delay-cycle" for c, _ in U.validate(cyc))))
    dl = U.node("d", "delay", "delay", [U.port("in", "in"), U.port("out", "out")], [U.param("init", 0, 0, 1)], delay={"amount": 1, "unit": "control-ticks"})
    fb = U.new_work("f", [a, b, dl], [U.edge("e1", "a", "out", "b", "in"), U.edge("e2", "b", "out", "d", "in"), U.edge("e3", "d", "out", "a", "in")], 1.0)
    ok.append(("feedback through delay runs", U.validate(fb) == [] and len(run(fb)["signals"]["a.out"]) == 30))
    # unit mismatch
    a2, b2 = chain(("a", "map", None, "m/s"), ("b", "map", "rad/s", None))
    um = U.new_work("u", [a2, b2], [U.edge("e1", "a", "out", "b", "in")], 1.0)
    ok.append(("unit mismatch rejected", any(c == "unit-mismatch" for c, _ in U.validate(um))))
    # unapproved edit is recorded, not applied
    prop = U.apply_edit(doc, [{"op": "set_param", "node": "couple", "param": "gain", "value": 2}], author="renat", approved=False)
    ok.append(("unapproved proposal not applied", prop["revision"] == doc["revision"] and U.structural_diff(doc, prop)["params_changed"] == []
               and prop["renat"]["history"][-1]["approved"] is False))
    # protected range gate
    prot = U.apply_edit(doc, [{"op": "protect", "range": [0.0, 1.5]}], author="artist")
    later = U.apply_edit(prot, [{"op": "set_param", "node": "gate_lead", "param": "t0", "value": 3.0}])
    inside = U.apply_edit(prot, [{"op": "set_param", "node": "gate_lead", "param": "rest", "value": 0.2}])
    ok.append(("edit outside protected range passes", protected_ok(prot, later)[0]))
    ok.append(("edit inside protected range refused", not protected_ok(prot, inside)[0]))
    # Table round trip restores RENAT units and keeps RENAT-only fields
    proj, rep = U.to_table_project(doc)
    back = U.from_table_project(proj, doc)
    ok.append(("round trip without edits is structurally identical", all(not v for v in U.structural_diff(doc, back).values())))
    ok.append(("round trip keeps intent and modules", back["renat"]["intent"] == doc["renat"]["intent"] and set(back["renat"]["modules"]) == set(doc["renat"]["modules"])))
    # Table V1's own parser
    if os.path.isdir(os.path.join(V1, "app", "src", "model")):
        f = tempfile.mktemp(suffix=".json")
        json.dump(proj, open(f, "w"))
        o = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", os.path.join(os.path.dirname(__file__), "table_v1_check.mts"), V1, f],
                           capture_output=True, text=True)
        ok.append(("Table V1 parseProject accepts the export", o.stdout and json.loads(o.stdout)["ok"]))
    else:
        print("SKIP Table V1 checkout not found")
    for name, good in ok:
        print("PASS" if good else "FAIL", name)
    return all(g for _, g in ok)


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
