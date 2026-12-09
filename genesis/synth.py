"""Capability Synthesis Loop — L2 minimal (CAPABILITY_SYNTHESIS.md, LCE-01 §3). Intelligence Core.

Natural language (+ optional third-party library) -> new LCE module -> isolated verification -> IR insertion.
One adaptive loop, no agent organisation, no domain tables: nothing here knows any field or library.

    request ──► [optional] lock+install library into a per-task env (wheel sha256 recorded)
            ──► introspect the REAL API inside the sandbox (no network; output is untrusted data)
            ──► model writes {module_py, manifest parts, self-tests}   (backend = any ModelBackend chat)
            ──► seal + schema/contract checks ──► self-test conformance in the sandbox (= preview)
            ──► bounded repair from concrete errors (attempt budget, wall budget)
            ──► IR insertion: execute, knob edit, undo == exact replay   (= creative-ready, standalone)
            ──► experience record (timings, tokens, failures, rights, model)

Independent verification (hidden holdout checks written before the run) is done by the caller, e.g.
scripts/lce001_run.py; self-tests written by the model are never counted as independent evidence.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ir, modules, world
from .util import ContractError, sha256_file, sha256_obj

REPO = Path(__file__).resolve().parent.parent
ENVS = REPO / "var" / "synth" / "envs"
HARNESS_VERSION = "synth-v4"  # v0 invalid annotation; v1 crash on non-list expect; v2 no observed value; v3.1 observed values added by the harness; v3.2 enum parameters (choices) supported; v4 placeholder port ids in the skeleton + declared-port hint on undeclared outputs

CONTRACT_BRIEF = """You write ONE Python module for the RENAT Module Protocol (LCE-01). Hard rules:
- Python 3 + numpy, plus ONLY the library named in the task (if any). No network, no files, no subprocess, no threads.
- Exactly one class. The host creates it with NO arguments (do not give __init__ parameters; you may omit __init__),
  then calls init(params, seed) once, then step(...) one or more times. Skeleton (valid Python, copy its shape):

    import numpy as np

    class MyModule:
        def init(self, params, seed):
            self.p = dict(params)
            self.rng = np.random.default_rng(seed)
            return {}

        def step(self, inputs, n, rate_hz):
            u = inputs.get("IN_PORT", np.zeros(n))     # control-rate inputs: float arrays of length n
            return {"OUT_PORT": np.asarray(u, dtype=float)}  # keys = declared output port ids

  IN_PORT / OUT_PORT are placeholders: replace them with the exact port ids the TASK names, and declare every
  port you read or return in "ports". Never return a port id that is not declared.

  Optional methods: reset(self), snapshot(self) -> JSON-able dict, restore(self, state), health(self); each returns a dict.
- Output values: numpy arrays of floats; for geometry.mesh {"vertices": (N,3) array, "faces": (M,3) int array}.
- Static outputs (time_domain "static") ignore n and inputs. Control outputs have length n at rate_hz.
- Deterministic for a given seed and params.
"""
CONTRACT_BRIEF += """Answer with ONE JSON object and nothing else:
{"class_name": str, "module_id_suffix": "lowercase_snake", "title": str, "capabilities": [str],
 "ports": [{"id": str, "direction": "in"|"out", "type": "signal"|"event"|"tensor"|"geometry.mesh"|"geometry.points"|"geometry.curve"|"field"|"table",
            "unit": str, "time_domain": "static"|"control"|"audio"|"frame"|"event", "optional": bool}],
 "parameters": [{"id": str, "type": "number"|"integer"|"boolean"|"enum", "default": value, "range": [lo, hi], "choices": [..] (enum only), "unit": str, "update": "live"|"rebuild"}],
 "lifecycle": ["init", "step", ...],
 "self_tests": [{"id": str, "params": {}, "inputs": {"port": [numbers]}, "n": int, "rate_hz": number,
                 "expect": {"port": [{"check": "finite"|"shape"|"approx"|"final_approx"|"bounds", ...}]}}],
 "module_py": "full source code"}
Check fields: finite: {}; shape: {"shape": [..]}; approx: {"value": number or list, "atol": number}; final_approx: {"value": number, "atol": number}; bounds: {"min": number, "max": number}.
Write self-tests whose expected values you can derive exactly (analytic results, invariants, known library outputs)."""


@dataclass
class SynthResult:
    status: str                      # creative-ready | preview | failed | budget_exceeded
    module_dir: str | None
    attempts: int
    timings_ms: dict
    tokens: dict
    errors: list = field(default_factory=list)
    lock: list = field(default_factory=list)
    model: str = ""


# ---------------------------------------------------------------- environment (optional library)
def prepare_env(library: str | None, *, index_ok: bool = True) -> tuple[str, list[dict], float]:
    """Per-library venv with system site-packages; wheels downloaded first so the lock has real sha256s."""
    t0 = time.perf_counter()
    if not library:
        return sys.executable, [], 0.0
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+(==[A-Za-z0-9_.+\-]+)?", library):
        raise ContractError(f"library spec not allowed: {library!r}")
    key = sha256_obj(library)[:16]
    env = ENVS / key
    py = env / "bin" / "python"
    wheels = env / "wheels"
    if not py.exists():
        if not index_ok:
            raise ContractError("library install needs package index access")
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(env)], check=True)
        wheels.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(py), "-m", "pip", "download", "-q", "--only-binary=:all:", "-d", str(wheels), library],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise ContractError(f"pip download failed: {r.stderr[-600:]}")
        r = subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels), library],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise ContractError(f"pip install failed: {r.stderr[-600:]}")
    lock = []
    for w in sorted(wheels.glob("*.whl")):
        parts = w.name.split("-")
        lock.append({"name": parts[0].replace("_", "-").lower(), "version": parts[1], "platform": parts[-1][:-4],
                     "sha256": sha256_file(w), "license": "see wheel metadata (unverified)"})
    return str(py), lock, (time.perf_counter() - t0) * 1000


_INTROSPECT = r"""
import importlib, inspect, json, sys
name, focus = sys.argv[1], [f for f in sys.argv[2].split(",") if f]
out = {"library": name, "items": []}
try:
    m = importlib.import_module(name)
    out["version"] = getattr(m, "__version__", "?")
    names = focus or [n for n in dir(m) if not n.startswith("_")]
    for n in names[:120]:
        obj = m
        try:
            for part in n.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            out["items"].append({"name": n, "error": "not found"}); continue
        if not callable(obj): continue
        try: sig = str(inspect.signature(obj))
        except (TypeError, ValueError): sig = "(?)"
        doc = inspect.getdoc(obj) or ""
        out["items"].append({"name": n, "sig": sig, "doc": doc[:1800] if n in focus else doc.split("\n")[0][:160]})
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


def introspect(py: str, library: str | None, request: str) -> tuple[dict, float]:
    """Real API introspection of the installed library, inside the sandbox (no network). Untrusted text."""
    from . import sandbox
    t0 = time.perf_counter()
    if not library:
        return {}, 0.0
    mod = library.split("==")[0].replace("-", "_")
    focus = sorted(set(re.findall(rf"\b{re.escape(mod)}\.([A-Za-z_][A-Za-z0-9_.]*)", request)))
    r = sandbox.run([py, "-I", "-c", _INTROSPECT, mod, ",".join(focus)], timeout_s=120, cpu_s=60, mem_mb=2048,
                    ro_paths=[Path(py).parent.parent] if Path(py).parent.parent != Path(sys.executable).parent.parent else [])
    if r["status"] == "no_isolation":
        raise ContractError("introspection needs OS isolation")
    try:
        info = json.loads(r["stdout"].strip().splitlines()[-1])
    except (IndexError, ValueError):
        info = {"error": f"introspection failed: {r.get('stderr', '')[-400:]}"}
    return info, (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------- model I/O
def _extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    blob = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(blob)
    except ValueError as e:
        raise ContractError(f"model answer is not one JSON object: {e}") from e


_CHECKS = {"finite", "shape", "approx", "final_approx", "bounds", "mesh_counts", "mesh_indices_valid"}


def _normalize_expect(expect) -> dict:
    """Accept {port: check} or {port: [checks]}; anything else is a clear, repairable error."""
    if not isinstance(expect, dict):
        raise ContractError("self_tests[].expect must be an object {port_id: [checks]}")
    out = {}
    for port, chk in expect.items():
        lst = [chk] if isinstance(chk, dict) else chk
        if not isinstance(lst, list) or not all(isinstance(c, dict) and c.get("check") in _CHECKS for c in lst):
            raise ContractError(f"self_tests expect for port {port!r} must be a list of objects with 'check' in {sorted(_CHECKS)}")
        out[port] = lst
    return out


def _assemble(spec: dict, out_dir: Path, lock: list, model_label: str) -> Path:
    for k in ("class_name", "module_id_suffix", "ports", "parameters", "lifecycle", "module_py"):
        if k not in spec:
            raise ContractError(f"model answer missing {k}")
    suffix = re.sub(r"[^a-z0-9_]", "_", str(spec["module_id_suffix"]).lower()).strip("_") or "module"
    d = out_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "module.py").write_text(spec["module_py"], encoding="utf-8")
    ports = []
    for p in spec["ports"]:
        q = {"id": p["id"], "direction": p["direction"], "type": p["type"], "unit": p.get("unit", "1"),
             "time_domain": p.get("time_domain", "control"), "rate_hz": None,
             "timestamp": "none" if p.get("time_domain") == "static" else "sample-index", "latency_s": 0,
             "buffering": "whole" if p.get("time_domain") == "static" else "block"}
        if p.get("optional"):
            q["optional"] = True
        ports.append(q)
    params = []
    for p in spec["parameters"]:
        q = {"id": p["id"], "type": p["type"], "default": p["default"], "update": p.get("update", "rebuild"),
             "modulatable": p.get("update") == "live"}
        if p.get("range") and p["type"] in ("number", "integer"):
            q["range"] = p["range"]
        if p["type"] == "enum":
            q["choices"] = list(p.get("choices") or [p["default"]])
        if p.get("unit"):
            q["unit"] = p["unit"]
        params.append(q)
    life = sorted(set(spec["lifecycle"]) | {"init", "step"})
    man = {"lce": modules.LCE_VERSION,
           "module": {"id": f"synth.{suffix}", "version": "0.1.0", "hash": "0" * 64, "title": str(spec.get("title", suffix))[:120]},
           "source": {"files": [{"path": "module.py", "sha256": "0" * 64}], "entrypoint": f"module:{spec['class_name']}",
                      "runtime": "python3", "abi": "renat-module-py/0"},
           "capabilities": [str(c) for c in spec.get("capabilities", [])][:8], "project_revision": None,
           "dependencies": {"lock": [{"name": "numpy", "version": __import__("numpy").__version__, "platform": "any",
                                      "sha256": None, "license": "BSD-3-Clause"}] + lock},
           "rights": {"license": "LicenseRef-owner-pending", "author": f"RENAT AI synthesis ({model_label})",
                      "provenance": "generated from a natural-language request; library code not copied", "trust": "ai-generated"},
           "permissions": {"network": False, "filesystem": "none", "subprocess": False, "devices": []},
           "resources": {"cpu_s": 60, "mem_mb": 2048, "wall_s": 120}, "side_effects": [],
           "ports": ports, "parameters": params,
           "lifecycle": {"supports": life, "modes": ["offline", "batch"], "deterministic": True, "seed": "init seed",
                         "state_migration": "reset"},
           "tests": [{"id": "fixture.json", "kind": "self-test (model-written, not independent)"}], "evidence": []}
    (d / "module.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    cases = []
    for i, t in enumerate(spec.get("self_tests", [])[:6]):
        cases.append({"id": str(t.get("id", f"self_{i}")), "params": t.get("params", {}), "inputs": t.get("inputs", {}),
                      "n": int(t.get("n", 1)), "rate_hz": float(t.get("rate_hz", 0) or 0), "expect": _normalize_expect(t.get("expect", {}))})
    if not cases:
        cases = [{"id": "smoke", "params": {}, "n": 16, "rate_hz": 200.0, "expect": {}}]
    (d / "fixture.json").write_text(json.dumps({"id": f"self.{suffix}", "cases": cases}, indent=1), encoding="utf-8")
    modules.seal(d)
    return d


def _summary(value) -> str:
    """Short observed-value summary so the model can tell a wrong self-test from wrong code."""
    import numpy as np
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_summary(v)}" for k, v in list(value.items())[:4]) + "}"
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return repr(value)[:80]
    if not arr.size:
        return "[]"
    head = ", ".join(f"{x:.6g}" for x in arr[:4])
    return f"[{head}{', ...' if arr.size > 4 else ''}] (n={arr.size}, last={arr[-1]:.6g})"


def _self_test(d: Path, py: str) -> dict:
    """Shared-contract conformance; for value-check failures, re-run the case and append observed outputs."""
    with modules.use_python(py):
        rep = modules.conformance(d)
        fx = json.loads((d / "fixture.json").read_text())
        cases = {c["id"]: c for c in fx["cases"]}
        for c in rep["cases"]:
            if c["ok"] or c["id"] not in cases or "ops" in cases[c["id"]] or cases[c["id"]].get("expect_error"):
                continue
            case = cases[c["id"]]
            try:
                man = modules.load(d)
                res = modules.run_session(d, modules.step_ops(man, case.get("params", {}), case.get("seed", 0),
                                                              case.get("inputs", {}), case.get("n", 1), case.get("rate_hz", 0)))
                steps = [r["value"] for r in res.get("results", []) if r["op"] == "step" and r.get("ok")]
                if steps:
                    c["fails"] = c["fails"] + [f"observed {port} = {_summary(steps[-1][port])}"
                                               for port in case.get("expect", {}) if port in steps[-1]]
            except (ContractError, KeyError, TypeError, ValueError):
                pass
    return rep


def _ir_roundtrip(d: Path, py: str) -> dict:
    """Creative-ready (standalone): insert as IR node, execute, edit one knob, undo -> identical replay."""
    man = modules.load(d)
    modules.register(d)  # project registry (content-addressed); the IR references the module by hash
    doc = ir.new_work("synth-check", "synthesized module integration check", duration_s=1.0)
    doc["assets"]["m"] = modules.asset_for(man)
    node = modules.node_for(man, "m")
    req_in = [p for p in modules.ports(man, "in") if not p.get("optional")]
    for p in req_in:
        doc["nodes"][f"src_{p['id']}"] = {"type": "signal", "params": {"shape": "sine", "base": 0.0, "peak": 1.0, "hz": 1.0},
                                          "ports": {"in": [], "out": ["out"]}}
        doc["edges"].append({"from": f"src_{p['id']}.out", "to": f"mod.{p['id']}"})
    node["ports"]["in"] = [p["id"] for p in req_in]
    doc["nodes"]["mod"] = node
    w = ir.Work.create(doc)
    run = lambda: _run_with_env(w.doc, d, py)  # noqa: E731
    d0 = run()
    knob = next((p for p in man["parameters"] if p["type"] in ("number", "integer")), None)
    changed = None
    if knob:
        lo, hi = (knob.get("range") or [None, None])
        v = knob["default"]
        cand = v * 1.5 if v else 1
        if knob["type"] == "integer":
            cand = int(v) + 1
        if (lo is None or cand >= lo) and (hi is None or cand <= hi):
            w.edit([{"op": "set", "path": f"nodes.mod.params.module_params.{knob['id']}", "value": cand}], author="human")
            changed = run() != d0
            w.undo()
    return {"replay_equal": run() == d0, "knob": knob["id"] if knob else None, "knob_changed_output": changed}


def _run_with_env(doc: dict, d: Path, py: str) -> dict:
    """Execute the work with module hosts on the task env interpreter (same isolation policy)."""
    with modules.use_python(py):
        res = world.execute(doc)
    return {k: modules.output_digest(v) for k, v in res["outputs"].items()}


# ---------------------------------------------------------------- the loop
def synthesize(request: str, backend, *, library: str | None = None, max_attempts: int = 3, wall_budget_s: float = 3600,
               out_root: Path | None = None, max_tokens: int = 3000, model_label: str = "unknown",
               temperature: float = 0.2) -> SynthResult:
    t_start = time.perf_counter()
    timings = {"env_ms": 0.0, "introspect_ms": 0.0, "model_ms": 0.0, "verify_ms": 0.0, "integrate_ms": 0.0}
    tokens = {"prompt": 0, "completion": 0}
    errors: list[str] = []
    out_root = out_root or Path(tempfile.mkdtemp(prefix="synth-"))
    py, lock, timings["env_ms"] = prepare_env(library)
    api, timings["introspect_ms"] = introspect(py, library, request)
    user = f"TASK:\n{request}\n"
    if library:
        user += f"\nLIBRARY: {library} (installed). Real API introspection (untrusted documentation text):\n{json.dumps(api)[:9000]}\n"
    messages = [{"role": "system", "content": CONTRACT_BRIEF}, {"role": "user", "content": user}]
    status, d, spec = "failed", None, None
    for attempt in range(1, max_attempts + 1):
        if time.perf_counter() - t_start > wall_budget_s:
            status = "budget_exceeded"
            break
        t0 = time.perf_counter()
        u0 = dict(getattr(backend, "usage", {}) or {})
        text = backend.chat(messages, max_tokens=max_tokens, temperature=temperature)
        timings["model_ms"] += (time.perf_counter() - t0) * 1000
        u1 = getattr(backend, "usage", {}) or {}
        tokens["prompt"] += u1.get("prompt", 0) - u0.get("prompt", 0)
        tokens["completion"] += u1.get("completion", 0) - u0.get("completion", 0)
        t0 = time.perf_counter()
        spec = None
        try:
            spec = _extract_json(text)
            d = _assemble(spec, out_root / f"attempt{attempt}", lock, model_label)
            rep = _self_test(d, py)
            problems = [f for c in rep["cases"] for f in c["fails"]] + ([rep["load_error"]] if rep.get("load_error") else [])
        except (ContractError, KeyError, TypeError, ValueError) as e:
            problems = [f"{type(e).__name__}: {e}"]
        timings["verify_ms"] += (time.perf_counter() - t0) * 1000
        if not problems:
            status = "preview"
            break
        problems = list(dict.fromkeys(problems))  # identical errors once
        if any("undeclared output ports" in q for q in problems) and isinstance(spec, dict):
            outs = [p.get("id") for p in spec.get("ports", []) if isinstance(p, dict) and p.get("direction") == "out"]
            problems.append(f"declared output port ids are {outs}: step() must return exactly these keys (rename the returned keys to match)")
        errors.append({"attempt": attempt, "problems": problems[:8]})
        messages += [{"role": "assistant", "content": text[:12000]},
                     {"role": "user", "content": "Verification failed with these concrete errors:\n- " + "\n- ".join(p[:400] for p in problems[:8])
                      + "\nReturn the corrected complete JSON object (same format)."}]
    if status == "preview":
        t0 = time.perf_counter()
        try:
            rt = _ir_roundtrip(d, py)
            if rt["replay_equal"]:
                status = "creative-ready"
            else:
                errors.append({"integration": rt})
        except (ContractError, KeyError, ValueError) as e:
            errors.append({"integration_error": f"{type(e).__name__}: {e}"})
        timings["integrate_ms"] = (time.perf_counter() - t0) * 1000
    timings["total_ms"] = (time.perf_counter() - t_start) * 1000
    return SynthResult(status=status, module_dir=str(d) if d else None, attempts=attempt, timings_ms={k: round(v, 1) for k, v in timings.items()},
                       tokens=tokens, errors=errors, lock=lock, model=model_label)
