"""Training data for the AI team from Table's law-invention work (2026-12-16): successes AND failures, each with
the dynamical reason it behaved as it did, every row re-executed from its serialized form before it is kept.

Rows (JSONL), one per candidate law (from composition of verified parts and from mutation of them):
  law            the program as RENAT's JSON tree (what the network writes)
  generator      compose | mutation, with parents
  stage          oracle verdict: accepted | dead | passthrough | not_steerable | no_descriptor | unstable_long | diverged
  categories     six behaviour categories (accepted only) and the raw descriptor
  linear         per input level (0, 0.5, 1), squashed as the forward model sees them (states and output as
                 tanh(x/3) and tanh(o), eigenvalues as signed log1p): resting state, residual, Jacobian eigenvalues ×scale, output
                 sensitivities — LOCAL facts only: they explain much (decay, ringing, dead output), not everything
  run            per drive (const, ramp, step, sine): output mean/std/range, max |state|, fraction of steps where a
                 tanh is saturated (|argument| > 3), first step the state left ±50 (if any)
  verify         the row was re-parsed from its JSON and re-run: same stage and same descriptor (to 1e-9)
  split          train | eval: eval = behaviour combinations in law_task.is_eval_combo (25% held out by hash) and
                 every combination of the T3v3 locked evaluation targets; failures split by law hash

    python -m genesis.compose_data --n 20000 --out research/table/compose-2026-12-16/handoff/rows.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time

import numpy as np

from . import compose as C
from . import invent, law_task


def sat_run(law: dict) -> dict:
    """The states themselves under each drive (the oracle sees only the output)."""
    t = np.arange(invent.N) * invent.DT
    out = {}
    for name, f in invent.DRIVES.items():
        u = f(t)
        s = np.full(2, 0.1) + 0.01 * np.arange(2)
        ys, smax, satn, left = [], 0.0, 0, None
        with np.errstate(all="ignore"):
            for k in range(invent.N):
                inner = [invent.ev(fi[1][2][1], s, u[k]) for fi in law["f"]]  # the tanh arguments
                satn += sum(abs(x) > 3 for x in inner if np.isfinite(x))
                d = np.array([invent.ev(fi, s, u[k]) for fi in law["f"]], float) * law["scale"]
                s = s + invent.DT * d
                if not np.all(np.isfinite(s)):
                    left = left if left is not None else k
                    break
                smax = max(smax, float(np.max(np.abs(s))))
                if left is None and smax > 50:
                    left = k
                ys.append(invent.ev(law["out"], s, u[k]))
        y = np.array(ys, float)
        y = y[np.isfinite(y)]
        out[name] = {"mean": round(float(y.mean()), 5) if len(y) else None, "std": round(float(y.std()), 5) if len(y) else None,
                     "range": round(float(np.ptp(y)), 5) if len(y) else None, "max_state": round(smax, 4),
                     "tanh_saturated": round(satn / (2 * invent.N), 4), "left_50_at": left}
    return out


def linear_detail(law: dict) -> list:
    v = C.linear(law)
    names = ["converged", "residual", "x0", "x1", "re_max_signed_log", "re_min_abs_log", "im_max_log", "out", "dout_ds0", "dout_ds1", "dout_du"]
    return [{"u": u, **{n: round(float(v[i * 11 + j]), 5) for j, n in enumerate(names)}} for i, u in enumerate((0.0, 0.5, 1.0))]


def diag(law: dict) -> dict:
    try:
        d = invent.diagnose(law)
    except Exception:  # noqa: BLE001
        return {"stage": "diverged"}
    return {"stage": d["stage"], "desc": d.get("desc")}


def row(law: dict, gen: dict, eval_combos: set) -> dict | None:
    d = diag(law)
    j = C.to_json(law)
    # re-parse and re-run: the recorded program must be the program that produced the recorded behaviour
    d2 = diag(C.to_law(json.loads(json.dumps(j))))
    same = d2["stage"] == d["stage"] and ((d.get("desc") is None and d2.get("desc") is None) or
                                         (d.get("desc") is not None and d2.get("desc") is not None and np.allclose(d["desc"], d2["desc"], atol=1e-9)))
    r = {"law": j, "generator": gen, "stage": d["stage"], "verify": {"replayed": same}}
    if d.get("desc") is not None:
        cats = law_task.categories(d["desc"])
        r["categories"], r["desc"] = cats, [round(float(x), 6) for x in d["desc"]]
        key = json.dumps(cats, sort_keys=True)
        r["split"] = "eval" if (law_task.is_eval_combo(key) or tuple(cats[q] for q in C.KEYS) in eval_combos) else "train"
    else:
        r["split"] = "eval" if int(hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:8], 16) / 2**32 < 0.25 else "train"
    r["linear"] = linear_detail(law)
    r["run"] = sat_run(law)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="research/genesis/fc/t3v3-2026-12-11/t3v3-train.jsonl")
    ap.add_argument("--eval-targets", default="research/genesis/fc/t3v3-2026-12-11/t3v3-eval-targets.jsonl")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    laws, _ = C.memory_laws(a.memory)
    parts = C.Parts(laws)
    eval_combos = set()
    for line in open(a.eval_targets, encoding="utf-8"):
        t = json.loads(line)
        c = t.get("categories") or t.get("combo") or t.get("target")
        if isinstance(c, str):
            c = json.loads(c)
        if isinstance(c, dict) and all(q in c for q in C.KEYS):
            eval_combos.add(tuple(c[q] for q in C.KEYS))
    saved = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.ops_for(3)
    stats = {"rows": 0, "replay_mismatch": 0, "stages": {}, "split": {}, "eval_target_combos": len(eval_combos)}
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for k in range(a.n):
            if k % 2 == 0:
                c = C.random_combo(parts, rng)
                law, gen = C.compose(parts, *c), {"kind": "compose", "parts": [c[0], c[2]], "states": [c[1], c[3]], "out": C.OUTS[c[4]], "scale": c[5]}
            else:
                i = rng.randrange(len(parts.laws))
                law = invent.mutate(parts.laws[i], rng)
                if int(law["n"]) != 2:
                    continue
                gen = {"kind": "mutation", "parent": i}
            r = row(law, gen, eval_combos)
            if not r["verify"]["replayed"]:
                stats["replay_mismatch"] += 1
                continue  # not kept: a row whose program does not reproduce its behaviour is contamination
            f.write(json.dumps(r) + "\n")
            stats["rows"] += 1
            stats["stages"][r["stage"]] = stats["stages"].get(r["stage"], 0) + 1
            stats["split"][r["split"]] = stats["split"].get(r["split"], 0) + 1
    invent.GEN_OPS1[:] = saved
    stats["seconds"] = round(time.time() - t0, 1)
    json.dump(stats, open(a.out.replace(".jsonl", "-stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
