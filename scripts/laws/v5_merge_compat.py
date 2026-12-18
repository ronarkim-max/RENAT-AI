"""v5 + export-fix merge-candidate compatibility check (user directive 12-18 13:23, item 3).

Checks, for legacy (v4, incl. frac/sign) and v5 (plog/pdiv) laws:
  1. serialisation round trip: law -> JSON -> law is identical and simulates bit-identically;
  2. Python <-> Rust parity: invent.simulate (numpy) vs `renat law-sim` (all four drives), max abs diff;
  3. LCE-01 export: genesis.lce_export.export -> conformance with the vendored contract tools AND with an external
     Table checkout's lce_conformance.py (path given as argv[1]); both must pass;
  4. both exporters (invent.lce_module_source, lce_export) agree with the interpreter.
Writes a JSON report to argv[2]. No network, no installs.
"""
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from genesis import invent, law_task, lce_export, modules  # noqa: E402

TABLE_TOOLS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
N_PER = int(sys.argv[3]) if len(sys.argv) > 3 else 40


def load_ext(path):
    spec = importlib.util.spec_from_file_location("ext_lce_conformance", path / "lce_conformance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def uses(e, names):
    if isinstance(e, (list, tuple)):
        return (e and e[0] in names) or any(uses(x, names) for x in e[1:])
    return False


def law_uses(law, names):
    return any(uses(f, names) for f in law["f"]) or uses(law["out"], names)


def gen(rng, want, n):
    out, tries = [], 0
    while len(out) < n and tries < 20000:
        tries += 1
        law = invent.random_law(rng)
        if want and not law_uses(law, want):
            continue
        if invent.simulate(law, np.sin(np.arange(invent.N) * invent.DT)) is None:
            continue
        out.append(law)
    return out


def run_set(tag, laws, ext):
    t = np.arange(invent.N) * invent.DT
    rep = {"n": len(laws), "roundtrip_ok": 0, "parity_max": 0.0, "parity_n": 0, "export_ok": 0, "ext_ok": 0,
           "src_vs_ev_max": 0.0, "fail": []}
    for i, law in enumerate(laws):
        back = json.loads(json.dumps(law))
        u = invent.DRIVES["sine"](t)
        y0, y1 = invent.simulate(law, u), invent.simulate(back, u)
        if json.loads(json.dumps(back)) == back and y0 is not None and np.array_equal(y0, y1):
            rep["roundtrip_ok"] += 1
        else:
            rep["fail"].append([i, "roundtrip"])
        try:
            py = {k: invent.simulate(law, f(t)) for k, f in invent.DRIVES.items()}
            rs = invent._sim_all(law, t)
            if invent._RUST_OK if hasattr(invent, "_RUST_OK") else True:
                for k, v in py.items():
                    if v is not None and rs.get(k) is not None:
                        rep["parity_max"] = max(rep["parity_max"], float(np.max(np.abs(np.asarray(rs[k]) - v))))
                rep["parity_n"] += 1
        except Exception as ex:  # noqa: BLE001
            rep["fail"].append([i, f"parity {type(ex).__name__}: {ex}"[:200]])
        ns = {}
        exec(invent.lce_module_source(law, "t"), ns)  # noqa: S102
        m = ns["Law"]()
        ys = []
        for x in u[:500]:
            ys.append(m.step(float(x), invent.DT))
        ref = invent.simulate(law, u)
        if ref is not None:
            rep["src_vs_ev_max"] = max(rep["src_vs_ev_max"], float(np.max(np.abs(np.asarray(ys) - ref[:500]))))
        with tempfile.TemporaryDirectory() as d:
            try:
                md = lce_export.export(law, Path(d) / "m", f"compat.{tag}{i}")
                r = modules.conformance(md, allow_unisolated=True)
                ok = bool(r.get("passed"))
                rep["export_ok"] += ok
                if not ok:
                    rep["fail"].append([i, "vendored conformance", json.dumps(r)[:300]])
                r2 = ext.conformance(str(md))  # Table checkout's own tools, reference executor (no isolation)
                ok2 = bool(r2.get("passed"))
                rep["ext_ok"] += ok2
                if not ok2:
                    rep["fail"].append([i, "external conformance", json.dumps(r2, default=str)[:300]])
            except ValueError as ex:
                rep["fail"].append([i, f"export {ex}"[:200]])
    return rep


def main():
    ext = load_ext(TABLE_TOOLS)
    rng = random.Random(20261218)
    report = {"table_tools": str(TABLE_TOOLS)}
    g1 = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.OPS1_V4  # v4 grammar (adds frac/sign etc.), legacy opset
    try:
        report["v4_frac_sign"] = run_set("v4", gen(rng, {"frac", "sign"}, N_PER), ext)
    finally:
        invent.GEN_OPS1[:] = g1
    report["v4_any"] = run_set("v4a", gen(rng, None, N_PER), ext)
    old = (list(invent.GEN_OPS1), list(invent.GEN_OPS2), invent.OPSET)
    invent.GEN_OPS1[:] = law_task.OPS1_V5
    invent.GEN_OPS2[:] = law_task.OPS2_V5
    invent.OPSET = 5
    try:
        report["v5_plog_pdiv"] = run_set("v5", gen(rng, {"plog", "pdiv"}, N_PER), ext)
    finally:
        invent.GEN_OPS1[:], invent.GEN_OPS2[:], invent.OPSET = old
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "fail"} | {"n_fail": len(v["fail"])}
                      for k, v in report.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
