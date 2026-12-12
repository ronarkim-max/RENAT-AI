"""RENAT Module Protocol (LCE-01 draft) — RENAT AI side.

The contract mechanics (hash rule, manifest validation, verification, parameters, session protocol,
checks, digests) live in ONE shared file, contracts/lce-01/tools/lce_conformance.py, used unchanged by
Renat Table V2. This module only adds what is RENAT-AI specific:
  - OS isolation policy (namespace sandbox; refuse unisolated runs except explicitly allowed first-party),
  - content-addressed standalone registry and IR asset/node helpers,
  - LCE manifests for built-in Genesis laws (UCR 0.1 bridge).
Table owns the authoritative runtime, scheduler, editor, UI generation and transactions.
"""
from __future__ import annotations

import functools
import importlib.util
import inspect
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .util import ContractError, sha256_file

REPO = Path(__file__).resolve().parent.parent
CONTRACT = REPO / "contracts" / "lce-01"
FIXTURES = CONTRACT / "fixtures"
DEFAULT_REGISTRY = REPO / "var" / "modules"

_spec = importlib.util.spec_from_file_location("lce_conformance", CONTRACT / "tools" / "lce_conformance.py")
lce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lce)
LCE_VERSION = lce.LCE_VERSION
HOST = lce.HOST


def _contract_errors(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except lce.LCEError as e:
            raise ContractError(str(e)) from e
    return wrap


validate_manifest = _contract_errors(lce.validate_manifest)
seal = _contract_errors(lce.seal)
load = _contract_errors(lce.load)
resolve_params = _contract_errors(lce.resolve_params)
step_ops = _contract_errors(lce.step_ops)
manifest_hash = lce.manifest_hash
ports = lce.ports
output_digest = lce.output_digest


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


# ---------------------------------------------------------------- isolation policy
_PY = {"exe": None}  # interpreter override for a task env (set via use_python); None = this interpreter


class use_python:
    """Context manager: run module hosts with a task env's interpreter (e.g. one with an extra library)."""
    def __init__(self, exe: str | None):
        self.exe, self.prev = exe, None

    def __enter__(self):
        self.prev, _PY["exe"] = _PY["exe"], self.exe
        return self

    def __exit__(self, *exc):
        _PY["exe"] = self.prev


def _executor(allow_unisolated: bool):
    def execute(argv, wd, module_dir, man):
        from . import sandbox
        # only the shared host and the module itself: not the repository (hidden checks, holdouts, keys)
        ro = [Path(HOST).parent, Path(module_dir)]
        if _PY["exe"]:
            argv = [_PY["exe"]] + argv[1:]
            ro.append(Path(_PY["exe"]).parent.parent)
        r = sandbox.run(argv, timeout_s=man["resources"]["wall_s"], cpu_s=max(1, int(man["resources"]["cpu_s"])),
                        mem_mb=max(man["resources"]["mem_mb"], 256), ro_paths=ro, workdir=wd,
                        # Keep BLAS scratch inside the isolated host's address-space budget.
                        extra_env={"OPENBLAS_NUM_THREADS": "1"})
        if r["status"] != "no_isolation":
            return {"status": r["status"], "stderr": r.get("stderr", ""), "isolation": r.get("isolation", "none")}
        if not (allow_unisolated and man["rights"]["trust"] == "first-party"):
            raise ContractError("no OS isolation available; refusing to run (only first-party modules with explicit allow)")
        return lce.execute_unisolated(argv, wd, module_dir, man)
    return execute


def run_session(module_dir, ops: list[dict], *, allow_unisolated: bool = False) -> dict:
    """Execute lifecycle ops in a fresh reference host; isolation is measured and reported, never assumed."""
    try:
        return lce.run_session(module_dir, ops, _executor(allow_unisolated))
    except lce.LCEError as e:
        raise ContractError(str(e)) from e


def conformance(module_dir, *, allow_unisolated: bool = False) -> dict:
    return lce.conformance(module_dir, _executor(allow_unisolated), host_label="genesis/sandbox+lce.modhost")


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
