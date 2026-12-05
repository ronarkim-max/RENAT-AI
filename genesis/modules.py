"""RENAT Module Protocol (LCE-01 draft) — RENAT AI side.

Scope (V2-NATIVE-01 / LCE-01 responsibility split):
  - RENAT AI: produce / seal / verify module manifests, run them in an isolated batch host for
    synthesis-time testing and the standalone path, and record evidence in the Experience registry.
  - Renat Table V2: the authoritative runtime, scheduler, editor, UI generation and transactions.
    Nothing here is a scheduler, bus, UI or second registry for Table; the standalone executor only
    resolves content-addressed modules for local replay with the SAME manifest and fixtures.

A module is content-addressed: module.hash = sha256(canonical manifest without hash/evidence), and
the manifest pins sha256 of every source file. Tampering is detected before execution.
"""
from __future__ import annotations

import copy
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .util import ContractError, sha256_file, sha256_obj

LCE_VERSION = "01-draft.1"
REPO = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO / "contracts" / "lce-01" / "module.schema.json"
FIXTURES = REPO / "contracts" / "lce-01" / "fixtures"
HOST = Path(__file__).resolve().parent / "modhost.py"
DEFAULT_REGISTRY = REPO / "var" / "modules"
ABI = "renat-module-py/0"  # class with init(params, seed) / step(inputs, n, rate_hz) / ... (see modhost.py)


# ---------------------------------------------------------------- manifest
def validate_manifest(man: dict) -> None:
    import jsonschema
    schema = json.loads(SCHEMA_PATH.read_text())
    try:
        jsonschema.validate(man, schema)
    except jsonschema.ValidationError as e:
        raise ContractError(f"module manifest: {e.message} at {list(e.absolute_path)}") from e
    ids = [p["id"] + ":" + p["direction"] for p in man["ports"]]
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate port id/direction")
    pids = [p["id"] for p in man["parameters"]]
    if len(pids) != len(set(pids)):
        raise ContractError("duplicate parameter id")
    for p in man["parameters"]:
        rng = p.get("range")
        if rng and p["type"] in ("number", "integer"):
            lo, hi = rng
            if (lo is not None and p["default"] < lo) or (hi is not None and p["default"] > hi):
                raise ContractError(f"parameter {p['id']} default outside range")
    for p in man["ports"]:
        if p["time_domain"] in ("control", "audio", "frame", "physics") and p.get("rate_hz") is None and p["direction"] == "out":
            pass  # rate follows the host clock; Table may pin it per project
    if man["permissions"]["network"] and man["rights"]["trust"] != "first-party":
        raise ContractError("network permission for non-first-party modules needs a separate human approval record")


def manifest_hash(man: dict) -> str:
    m = copy.deepcopy(man)
    m["module"].pop("hash", None)
    m.pop("evidence", None)
    return sha256_obj(m)


def seal(module_dir: str | Path) -> dict:
    """Recompute file hashes and module.hash in place (author-side step)."""
    d = Path(module_dir)
    man = json.loads((d / "module.json").read_text())
    for f in man["source"]["files"]:
        f["sha256"] = sha256_file(d / f["path"])
    man["module"]["hash"] = "0" * 64
    man["module"]["hash"] = manifest_hash(man)
    validate_manifest(man)
    (d / "module.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return man


def load(module_dir: str | Path) -> dict:
    """Load and verify a module directory. Raises ContractError on any mismatch."""
    d = Path(module_dir)
    man = json.loads((d / "module.json").read_text())
    validate_manifest(man)
    for f in man["source"]["files"]:
        p = (d / f["path"]).resolve()
        if d.resolve() not in p.parents:
            raise ContractError(f"source path escapes module dir: {f['path']}")
        if sha256_file(p) != f["sha256"]:
            raise ContractError(f"source file hash mismatch: {f['path']}")
    if manifest_hash(man) != man["module"]["hash"]:
        raise ContractError("module.hash mismatch (manifest changed after sealing)")
    return man


def ports(man: dict, direction: str) -> list[dict]:
    return [p for p in man["ports"] if p["direction"] == direction]


def resolve_params(man: dict, given: dict) -> dict:
    out = {}
    known = {p["id"]: p for p in man["parameters"]}
    extra = set(given) - set(known)
    if extra:
        raise ContractError(f"unknown parameters {sorted(extra)}")
    for pid, p in known.items():
        v = given.get(pid, p["default"])
        if p["type"] == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            raise ContractError(f"parameter {pid} must be integer")
        if p["type"] == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            raise ContractError(f"parameter {pid} must be number")
        if p["type"] in ("number", "integer") and p.get("range"):
            lo, hi = p["range"]
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                raise ContractError(f"parameter {pid}={v} outside {p['range']}")
        if p["type"] == "enum" and v not in p.get("choices", []):
            raise ContractError(f"parameter {pid} not in choices")
        out[pid] = v
    return out


# ---------------------------------------------------------------- registry (content-addressed, standalone only)
def register(module_dir: str | Path, registry: str | Path = DEFAULT_REGISTRY) -> dict:
    man = load(module_dir)
    dst = Path(registry) / man["module"]["hash"]
    if not dst.exists():
        Path(registry).mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=registry))
        for f in ["module.json"] + [x["path"] for x in man["source"]["files"]]:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(module_dir) / f, tmp / f)
        tmp.rename(dst)
    load(dst)
    return {"hash": man["module"]["hash"], "id": man["module"]["id"], "version": man["module"]["version"], "path": str(dst)}


def resolve(module_hash: str, roots: list[Path] | None = None) -> Path:
    roots = roots or [DEFAULT_REGISTRY]
    for r in roots:
        cand = Path(r) / module_hash
        if (cand / "module.json").exists():
            load(cand)
            return cand
    if FIXTURES.exists():  # sealed shared fixtures are addressable too
        for d in FIXTURES.iterdir():
            if (d / "module.json").exists():
                try:
                    if json.loads((d / "module.json").read_text())["module"]["hash"] == module_hash:
                        load(d)
                        return d
                except (KeyError, ValueError):
                    continue
    raise ContractError(f"module {module_hash[:12]} not found in registry")


def asset_for(man: dict) -> dict:
    """IR asset entry referencing a module (no new IR top-level key: modules live in `assets`)."""
    return {"kind": "module", "lce": LCE_VERSION, "module_id": man["module"]["id"], "version": man["module"]["version"],
            "sha256": man["module"]["hash"], "rights": man["rights"]}


def node_for(man: dict, asset_id: str, params: dict | None = None) -> dict:
    return {"type": "module", "params": {"asset": asset_id, "module_params": resolve_params(man, params or {})},
            "ports": {"in": [p["id"] for p in ports(man, "in")], "out": [p["id"] for p in ports(man, "out")]}}


# ---------------------------------------------------------------- isolated batch sessions
def run_session(module_dir: str | Path, ops: list[dict], *, allow_unisolated: bool = False) -> dict:
    """Execute lifecycle ops in a fresh host process. Isolation is measured, never assumed."""
    from . import sandbox
    d = Path(module_dir).resolve()
    man = load(d)
    session = {"module_dir": str(d), "entrypoint": man["source"]["entrypoint"],
               "declared": {"in": [p["id"] for p in ports(man, "in")], "out": [p["id"] for p in ports(man, "out")]},
               "supports": man["lifecycle"]["supports"], "ops": ops}
    wd = Path(tempfile.mkdtemp(prefix="renat-mod-"))
    (wd / "session.json").write_text(json.dumps(session, allow_nan=False))
    res_cpu, res_mem, res_wall = man["resources"]["cpu_s"], man["resources"]["mem_mb"], man["resources"]["wall_s"]
    t0 = time.perf_counter()
    argv = [sys.executable, "-I", str(HOST), str(wd / "session.json"), str(wd / "result.json")]
    r = sandbox.run(argv, timeout_s=res_wall, cpu_s=max(1, int(res_cpu)), mem_mb=max(res_mem, 256),
                    ro_paths=[REPO, d], workdir=wd)
    isolation = r.get("isolation", "none")
    if r["status"] == "no_isolation":
        trusted = man["rights"]["trust"] == "first-party"
        if not (allow_unisolated and trusted):
            shutil.rmtree(wd, ignore_errors=True)
            raise ContractError("no OS isolation available; refusing to run (only first-party modules with explicit allow)")
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=res_wall)
            r = {"status": "ok" if p.returncode == 0 else "error", "returncode": p.returncode, "stderr": p.stderr[-4000:]}
        except subprocess.TimeoutExpired:
            r = {"status": "timeout", "returncode": None, "stderr": ""}
        isolation = "none"
    wall = round((time.perf_counter() - t0) * 1000, 1)
    out = {"module": man["module"], "isolation": isolation, "host_status": r["status"], "wall_ms": wall}
    rp = wd / "result.json"
    if rp.exists():
        out.update(json.loads(rp.read_text()))
    else:
        out["fatal"] = f"host produced no result ({r['status']}): {r.get('stderr', '')[-800:]}"
    shutil.rmtree(wd, ignore_errors=True)
    return out


def step_ops(man: dict, params: dict, seed: int, inputs: dict, n: int, rate_hz: float) -> list[dict]:
    return [{"op": "init", "params": resolve_params(man, params), "seed": seed},
            {"op": "step", "inputs": inputs, "n": n, "rate_hz": rate_hz}]


# ---------------------------------------------------------------- conformance (shared with Table V2)
def _close(a, b, atol: float) -> bool:
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(_close(a[k], b[k], atol) for k in b)
    try:
        return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=atol, rtol=0))
    except (ValueError, TypeError):
        return a == b


def _checks(name: str, value, spec: dict) -> list[str]:
    """Property checks named in fixture.json; evaluated on the observed output."""
    fails = []
    for chk in spec:
        kind = chk["check"]
        if kind == "mesh_counts":
            v, f = len(value["vertices"]), len(value["faces"])
            if (v, f) != (chk["vertices"], chk["faces"]):
                fails.append(f"{name}: mesh counts {v},{f} != {chk['vertices']},{chk['faces']}")
        elif kind == "mesh_indices_valid":
            nv = len(value["vertices"])
            fa = np.asarray(value["faces"])
            if fa.size and (fa.min() < 0 or fa.max() >= nv):
                fails.append(f"{name}: face index out of range")
        elif kind == "approx":
            if not _close(value, chk["value"], chk["atol"]):
                fails.append(f"{name}: {value} !≈ {chk['value']} (atol {chk['atol']})")
        elif kind == "final_approx":
            last = float(np.asarray(value, dtype=float)[-1])
            if abs(last - chk["value"]) > chk["atol"]:
                fails.append(f"{name}: final {last} !≈ {chk['value']} (atol {chk['atol']})")
        elif kind == "bounds":
            arr = np.asarray(value, dtype=float)
            if arr.min() < chk["min"] or arr.max() > chk["max"]:
                fails.append(f"{name}: outside [{chk['min']}, {chk['max']}]")
        else:
            fails.append(f"unknown check {kind}")
    return fails


def output_digest(value) -> str:
    """Tolerance-quantized digest (1e-9) for cross-implementation comparison of small outputs."""
    def q(v):
        if isinstance(v, dict):
            return {k: q(v[k]) for k in sorted(v)}
        arr = np.asarray(v, dtype=float)
        return np.round(arr, 9).tolist()
    return sha256_obj(q(value))


def conformance(module_dir: str | Path, *, allow_unisolated: bool = False) -> dict:
    """Run fixture.json cases for a module; returns a report both standalone and Table can emit."""
    d = Path(module_dir)
    fx = json.loads((d / "fixture.json").read_text())
    report = {"lce": LCE_VERSION, "fixture": fx["id"], "cases": [], "host": "genesis.modhost", "passed": True}
    try:
        man = load(d)
    except ContractError as e:
        ok = fx.get("expect_load_error") is not None and fx["expect_load_error"] in str(e)
        report.update(passed=ok, load_error=str(e))
        return report
    report["module"] = man["module"]
    for case in fx["cases"]:
        ops = case["ops"] if "ops" in case else step_ops(man, case.get("params", {}), case.get("seed", 0),
                                                          case.get("inputs", {}), case.get("n", 1), case.get("rate_hz", 0))
        res = run_session(d, ops, allow_unisolated=allow_unisolated)
        fails = []
        if fx.get("requires_isolation") and res.get("isolation") in (None, "none"):
            fails.append("fixture requires OS isolation; host ran with isolation=none")
        if res.get("fatal"):
            fails.append(res["fatal"])
        results = res.get("results", [])
        expect_err = case.get("expect_error")
        if expect_err:
            if not any((not r["ok"]) and expect_err in r.get("error", "") for r in results):
                fails.append(f"expected error containing {expect_err!r}")
        else:
            for r in results:
                if not r["ok"]:
                    fails.append(f"{r['op']}: {r['error']}")
            if not fails:
                outs = {}
                for i, r in enumerate(results):
                    if r["op"] == "step":
                        outs.setdefault("step", []).append(r["value"])
                    if r["op"] == "snapshot":
                        outs.setdefault("snapshot", []).append(r["value"])
                last_step = outs.get("step", [{}])[-1]
                for port, spec in case.get("expect", {}).items():
                    if port.startswith("@"):  # cross-op properties
                        if port == "@resume_equals_uninterrupted":
                            a = np.asarray(outs["step"][spec["a"]][spec["port"]])
                            b = np.concatenate([np.asarray(outs["step"][i][spec["port"]]) for i in spec["b"]])
                            if not np.allclose(a, b, atol=spec["atol"], rtol=0):
                                fails.append("snapshot/restore resume differs from uninterrupted run")
                        continue
                    if port not in last_step:
                        fails.append(f"missing output {port}")
                        continue
                    fails += _checks(port, last_step[port], spec)
                case_digest = {p: output_digest(v) for p, v in last_step.items()}
            else:
                case_digest = {}
        report["cases"].append({"id": case["id"], "ok": not fails, "fails": fails, "isolation": res.get("isolation"),
                                "wall_ms": res.get("wall_ms"), "op_ms": [r.get("ms") for r in results],
                                "digest": None if expect_err else case_digest})
        report["passed"] &= not fails
    return report


# ---------------------------------------------------------------- UCR 0.1 bridge for built-in laws
_PORT_TD = {"audio": "audio", "image-seq": "frame", "field2d-seq": "frame", "pointcloud": "static"}
_PORT_TYPE = {"signal": "signal", "signal[n]": "signal", "audio": "signal", "image-seq": "texture",
              "field2d-seq": "field", "pointcloud": "geometry.points"}


def law_manifest(kind: str) -> dict:
    """LCE manifest view of a built-in Genesis law (first-party, executed natively by world.py)."""
    from . import ucr, world
    from .laws import LAW_SPECS
    spec = LAW_SPECS[kind]
    fn = world.LAW_KINDS[kind]

    def port(name, direction):
        t, unit, rng = ucr.PORT_TYPES.get(name, ("signal", "any", [None, None]))
        return {"id": name, "direction": direction, "type": _PORT_TYPE.get(t, "signal"), "unit": unit, "range": rng,
                "time_domain": _PORT_TD.get(t, "control"), "rate_hz": world.CONTROL_HZ if _PORT_TD.get(t, "control") == "control" else None,
                "timestamp": "sample-index", "latency_s": 0.0, "buffering": "whole"}

    man = {"lce": LCE_VERSION,
           "module": {"id": f"genesis.law.{kind}", "version": "0.1.0", "hash": "0" * 64},
           "source": {"files": [{"path": f"{fn.__module__.replace('.', '/')}.py", "sha256": sha256_file(inspect.getsourcefile(fn))}],
                      "entrypoint": f"{fn.__module__.split('.')[-1]}:{fn.__name__}", "runtime": "python3", "abi": "genesis.world/law-0"},
           "capabilities": [f"law.{spec['domain']}"], "project_revision": None,
           "dependencies": {"lock": [{"name": "numpy", "version": np.__version__, "platform": "any", "sha256": None, "license": "BSD-3-Clause"}]},
           "rights": {"license": "repository license", "author": "RENAT Genesis", "provenance": "self-written", "trust": "first-party"},
           "permissions": {"network": False, "filesystem": "none", "subprocess": False, "devices": []},
           "resources": {"cpu_s": 10, "mem_mb": 256, "wall_s": 10},
           "side_effects": [],
           "ports": [port(p, "in") for p in spec["in"]] + [port(p, "out") for p in spec["out"]],
           "parameters": [{"id": k, "type": "number", "default": v, "update": "rebuild", "modulatable": False}
                          for k, v in spec["params"].items()],
           "lifecycle": {"supports": ["init", "step"], "modes": ["offline", "batch"], "deterministic": True,
                         "seed": "world.seed + node id", "state_migration": "none"},
           "tests": [{"id": "tests/test_g1prep.py", "kind": "unit"}], "evidence": []}
    man["module"]["hash"] = manifest_hash(man)
    return man


from . import modnode as _modnode  # noqa: E402,F401  (registers the `module` IR node)
