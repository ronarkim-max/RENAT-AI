"""LCE-001 (RENAT AI side): natural language -> new module, graded by PRE-REGISTERED hidden checks.

    python scripts/lce001_run.py --url http://127.0.0.1:8080/v1 --model local --label qwen3.5-4b-q4km-cpu \
        --tasks research/genesis/lce/lce001-ai-holdout-v0.json --out var/lce001/run.jsonl [--only id,...]

The hidden checks below are the grader; the model never sees them. A task counts as independently
verified only if synthesis reached at least 'preview' AND every hidden check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis import experience, modules, synth  # noqa: E402
from genesis.backends import OpenAICompatBackend  # noqa: E402
from genesis.model import ModelManifest  # noqa: E402
from genesis.util import ContractError, sha256_file  # noqa: E402


def _input(spec: str, n: int, rate: float) -> list:
    kind, val = spec.split(":")
    t = np.arange(n) / rate
    if kind == "sine":
        return np.sin(2 * np.pi * float(val) * t).tolist()
    raise ValueError(spec)


def _run(d, py, params, inputs, n, rate, seed=0, split=None):
    man = modules.load(d)
    p = modules.resolve_params(man, params)
    ops = [{"op": "init", "params": p, "seed": seed}]
    if split:
        ops += [{"op": "step", "inputs": {k: v[:split] for k, v in inputs.items()}, "n": split, "rate_hz": rate},
                {"op": "step", "inputs": {k: v[split:] for k, v in inputs.items()}, "n": n - split, "rate_hz": rate}]
    else:
        ops.append({"op": "step", "inputs": inputs, "n": n, "rate_hz": rate})
    with modules.use_python(py):
        res = modules.run_session(d, ops)
    bad = [r for r in res.get("results", []) if not r["ok"]]
    if res.get("fatal") or bad:
        raise ContractError(res.get("fatal") or bad[0]["error"])
    return [r["value"] for r in res["results"] if r["op"] == "step"]


def _lorenz_ref(p, steps):
    s, r, b, dt = p["sigma"], p["rho"], p["beta"], p["dt"]
    f = lambda v: np.array([s * (v[1] - v[0]), v[0] * (r - v[2]) - v[1], v[0] * v[1] - b * v[2]])  # noqa: E731
    v, out = np.array([1.0, 1.0, 1.0]), [np.array([1.0, 1.0, 1.0])]
    for _ in range(steps):
        k1 = f(v); k2 = f(v + dt / 2 * k1); k3 = f(v + dt / 2 * k2); k4 = f(v + dt * k3)  # noqa: E702
        v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(v)
    return np.array(out)


def hidden_check(d, py, h) -> tuple[bool, str]:
    n, rate = int(h["n"]), float(h["rate_hz"])
    inputs = {k: _input(v, n, rate) for k, v in h.get("input", {}).items()}
    try:
        if h["check"] == "split_equals_whole":
            whole = np.asarray(_run(d, py, h["params"], inputs, n, rate)[0][h["port"]], dtype=float)
            parts = _run(d, py, h["params"], inputs, n, rate, split=h["split"])
            joined = np.concatenate([np.asarray(x[h["port"]], dtype=float) for x in parts])
            return bool(np.allclose(whole, joined, atol=h["atol"], rtol=0)), "split vs whole"
        if h["check"] == "seed_deterministic":
            a = np.asarray(_run(d, py, h["params"], inputs, n, rate, seed=7)[0][h["port"]])
            b = np.asarray(_run(d, py, h["params"], inputs, n, rate, seed=7)[0][h["port"]])
            c = np.asarray(_run(d, py, h["params"], inputs, n, rate, seed=8)[0][h["port"]])
            return bool(np.array_equal(a, b) and not np.array_equal(a, c)), "same seed equal, other seed differs"
        y = np.asarray(_run(d, py, h["params"], inputs, n, rate, seed=int(h.get("seed", 0)))[0][h["port"]], dtype=float)
    except (ContractError, KeyError, ValueError, IndexError) as e:
        return False, f"{type(e).__name__}: {str(e)[:200]}"
    c = h["check"]
    if c == "first_approx":
        return bool(abs(y.ravel()[0] - h["value"]) <= h["atol"]), f"{y.ravel()[0]}"
    if c == "first_below":
        return bool(y.ravel()[0] < h["value"]), f"{y.ravel()[0]}"
    if c == "tail_peak_between":
        pk = float(np.max(np.abs(y[-h["tail"]:])))
        return h["min"] <= pk <= h["max"], f"peak {pk:.4f}"
    if c == "tail_peak_below":
        pk = float(np.max(np.abs(y[-h["tail"]:])))
        return pk < h["value"], f"peak {pk:.2e}"
    if c == "shape":
        return list(y.shape) == h["shape"], f"{list(y.shape)}"
    if c == "abs_max_below":
        return bool(np.all(np.isfinite(y)) and np.max(np.abs(y)) < h["value"]), f"{np.max(np.abs(y)):.2f}"
    if c == "last_norm_below":
        return bool(np.linalg.norm(y[-1]) < h["value"]), f"{np.linalg.norm(y[-1]):.2e}"
    if c == "rk4_lorenz_reference":
        ref = _lorenz_ref(h["params"], h["params"]["steps"])
        ok = (y.shape == (3, 3)) and (np.allclose(y, ref[:3], atol=h["atol"]) or np.allclose(y, ref[1:4], atol=h["atol"]))
        return bool(ok), "start-inclusive or exclusive accepted"
    if c == "nonincreasing_integers":
        return bool(np.all(np.diff(y) <= 0) and np.all(y == np.round(y))), "monotone integers"
    if c == "index_within":
        v = y[h["index"]]
        return h["min"] <= v <= h["max"], f"{v}"
    if c == "sum_approx":
        return bool(abs(float(np.sum(y)) - h["value"]) <= h["atol"]), f"{float(np.sum(y))}"
    if c == "argmax_equals":
        return int(np.argmax(y)) == h["index"], f"argmax {int(np.argmax(y))}"
    if c == "index_approx":
        v = float(y.ravel()[h["index"]])
        return bool(abs(v - h["value"]) <= h["atol"]), f"{v}"
    if c == "sequence_equals":
        ok = y.ravel().shape[0] == len(h["value"]) and np.array_equal(np.round(y.ravel()), np.asarray(h["value"], dtype=float))
        return bool(ok), f"{np.round(y.ravel())[:20].tolist()}"
    if c == "autocorr_period":
        z = y[len(y) // 4:] - np.mean(y[len(y) // 4:])
        ac = np.correlate(z, z, "full")[len(z) - 1:]
        lo = max(2, h["period"] // 2)
        p = lo + int(np.argmax(ac[lo: 2 * h["period"]]))
        return abs(p - h["period"]) <= h["tol"], f"period {p}"
    if c == "decays":
        q = len(y) // 8
        a, b = float(np.max(np.abs(y[:q]))), float(np.max(np.abs(y[-q:])))
        return bool(a > 0 and b / a < h["ratio_below"]), f"tail/head {b / a if a else float('nan'):.3f}"
    if c == "grid_dijkstra_reference":
        import heapq
        R, C, sd = h["params"]["rows"], h["params"]["cols"], int(h.get("seed", 0))
        cost = lambda r, c2: 1 + ((r * 7 + c2 * 3 + sd) % 5)  # noqa: E731
        dist = {(0, 0): 0}
        pq = [(0, 0, 0)]
        while pq:
            dd, r, c2 = heapq.heappop(pq)
            if dd > dist.get((r, c2), 1e18):
                continue
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c2 + dc
                if 0 <= nr < R and 0 <= nc < C and dd + cost(nr, nc) < dist.get((nr, nc), 1e18):
                    dist[(nr, nc)] = dd + cost(nr, nc)
                    heapq.heappush(pq, (dist[(nr, nc)], nr, nc))
        ref = dist[(R - 1, C - 1)]
        return bool(abs(float(y.ravel()[0]) - ref) < 1e-9), f"{float(y.ravel()[0])} vs {ref}"
    return False, f"unknown check {c}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="local")
    ap.add_argument("--label", required=True)
    ap.add_argument("--weights-sha256")
    ap.add_argument("--tasks", default="research/genesis/lce/lce001-ai-holdout-v0.json")
    ap.add_argument("--out", default="var/lce001/run.jsonl")
    ap.add_argument("--only")
    ap.add_argument("--max-tokens", type=int, default=3000)
    a = ap.parse_args()
    spec = json.loads(Path(a.tasks).read_text())
    man = ModelManifest(model_id=a.label, lineage="external", upstream=a.label, architecture="see label", tokenizer="model",
                        license="see model card", weights_sha256=a.weights_sha256, runtime="llama.cpp", precision="gguf",
                        modality=["text"], resource_envelope={})
    be = OpenAICompatBackend(man, a.url, a.model, timeout_s=3600)
    be.load()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reg = experience.ExperienceRegistry(out.parent / "experience.jsonl")
    only = set(a.only.split(",")) if a.only else None
    for task in spec["tasks"]:
        if only and task["id"] not in only:
            continue
        t0 = time.time()
        r = synth.synthesize(task["request"], be, library=task["library"], max_attempts=spec["budget"]["max_attempts"],
                             wall_budget_s=spec["budget"]["wall_s_per_task"], out_root=out.parent / "modules" / task["id"],
                             max_tokens=a.max_tokens, model_label=a.label)
        hidden = []
        if r.status in ("preview", "creative-ready"):
            py = synth.prepare_env(task["library"])[0]
            hidden = [dict(zip(("ok", "detail"), hidden_check(r.module_dir, py, h)), check=h["check"]) for h in task["hidden"]]
        verified = bool(hidden) and all(h["ok"] for h in hidden)
        row = {"task": task["id"], "family": task["family"], "library": task["library"], "model": a.label,
               "tasks_sha256": sha256_file(a.tasks), "harness": synth.HARNESS_VERSION, "status": r.status, "independently_verified": verified,
               "hidden": hidden, "attempts": r.attempts, "timings_ms": r.timings_ms, "tokens": r.tokens, "errors": r.errors,
               "module_dir": r.module_dir, "module_hash": modules.load(r.module_dir)["module"]["hash"] if r.module_dir and r.status != "failed" else None,
               "lock": r.lock, "wall_s": round(time.time() - t0, 1)}
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        reg.append({"id": f"lce001:{a.label}:{task['id']}:{int(t0)}", "kind": "run", "origin": "model_output", "task": "lce001-synthesis",
                    "family": task["family"], "split": "holdout",
                    "rights": {"license": "self-generated", "consent": False, "note": "generated code, holdout only", "uses": ["reference", "analysis"]},
                    "verification": {"status": "passed" if verified else "failed", "hidden": hidden, "synth_status": r.status},
                    "payload": {k: row[k] for k in ("model", "attempts", "timings_ms", "tokens", "module_hash", "library")}})
        print(json.dumps({k: row[k] for k in ("task", "status", "independently_verified", "attempts", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
