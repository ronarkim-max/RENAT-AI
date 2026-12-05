"""IR node `module` for the standalone path (LCE-01 draft), kept OUTSIDE the locked grader files.

world.py / laws.py / compile.py / bench.py are hashed into the creative-bench-v2 lock, so new node
types register here through world.node instead of editing the executor. Imported by genesis.modules.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import world
from .util import ContractError, sha256_bytes


@world.node("module")
def _module(p, inp, ctx):
    """External RENAT Module Protocol node: content-addressed, executed in an isolated batch host.

    Referenced through an IR asset (kind=module, sha256=module hash): no new IR key, no core rebuild.
    Standalone replay only; Renat Table V2 runs modules in its own runtime with the same manifest.
    """
    from . import modules
    asset = ctx.doc["assets"].get(p["asset"])
    if not asset or asset.get("kind") != "module":
        raise ContractError(f"module node needs a module asset, got {p.get('asset')!r}")
    d = modules.resolve(asset["sha256"])
    man = modules.load(d)
    seed = int(ctx.rng(p["_id"]).integers(0, 2**31 - 1))
    inputs = {k: np.asarray(v, dtype=float).tolist() for k, v in inp.items()}
    ops = modules.step_ops(man, p.get("module_params", {}), seed, inputs, ctx.n, world.CONTROL_HZ)
    allow = bool(ctx.doc["permissions"].get("unisolated_first_party_modules", False))
    res = modules.run_session(d, ops, allow_unisolated=allow)
    if res.get("fatal"):
        raise ContractError(f"module {man['module']['id']}: {res['fatal']}")
    if not all(r["ok"] for r in res["results"]):
        raise ContractError(f"module {man['module']['id']}: " + "; ".join(r.get("error", "") for r in res["results"] if not r["ok"]))
    step = [r for r in res["results"] if r["op"] == "step"][-1]
    out = {}
    for port, val in step["value"].items():
        out[port] = {k: np.asarray(v) for k, v in val.items()} if isinstance(val, dict) else np.asarray(val, dtype=float)
    out["_obs"] = {"module": man["module"]["id"], "hash": man["module"]["hash"][:16], "isolation": res["isolation"],
                   "wall_ms": res["wall_ms"], "step_ms": step.get("ms")}
    return out


def write_mesh_ply(path, verts: np.ndarray, faces: np.ndarray) -> str:
    head = (f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    body = "".join(f"{x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in verts)
    body += "".join(f"{len(f)} " + " ".join(str(int(i)) for i in f) + "\n" for f in faces)
    Path(path).write_text(head + body)
    return sha256_bytes(Path(path).read_bytes())


def render_artifacts(result: dict, doc: dict, out_dir) -> dict:
    """world.render_artifacts plus geometry outputs from modules (mesh -> PLY)."""
    hashes = world.render_artifacts(result, doc, out_dir)
    for key, val in result["outputs"].items():
        if isinstance(val, dict) and "vertices" in val and "faces" in val:
            hashes[f"{key.replace('.', '_')}.ply"] = write_mesh_ply(Path(out_dir) / f"{key.replace('.', '_')}.ply",
                                                                    val["vertices"], val["faces"])
    return hashes
