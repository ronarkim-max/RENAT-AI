"""E1 cost rule harness (PREREG-E1 5.3-6, 8.2; FINAL-CONFIG.final_eval.cost_rule).

The wall-clock judgement uses ONLY this uncontended re-timing:
  20 final combinations x 1 seed x arms A, B, C, run alone (no other CPU job).

Fixed rules (written 12-18 before any cost number; FINAL-CONFIG says "20 final combinations x 1 seed" but not
which ones, so these are fixed here):
  - combinations: the 20 E1-final combinations with the smallest SHA-256("E1-cost|" + "|".join(key)) hex digest;
  - training seed 10 (the first final training seed), search seed 0;
  - each search uses the same rng as the final run: random.Random(7919*sseed + 104729*ci + 13*tseed), ci = index of
    the combination in the full E1-final list, so the hit of each search is reproducible against final-s*.jsonl;
  - order: per combination A, B, C (interleaved, so drift in machine state does not hit one arm only);
  - torch 1 thread, as in the final evaluation (e1_run.evaluate);
  - the search is timed with time.perf_counter around the arm call (model loading excluded).

Uncontended guard: refuses to start unless var/e1/pipeline_final.done exists, the 1-min load average is <= --max-load
and no other python process (and no other process at all above 20% of one core) uses CPU over a sampling window.
During the run every search records the CPU ticks other processes used in that window; a search where they used
more than 10% of its wall time is flagged contended, and the exit code is 3 (re-run the whole timing alone).

  nice -n 0 python3 scripts/laws/e1_cost.py run   [--out var/e1/cost.jsonl] [--max-load 0.5]
  python3 scripts/laws/e1_cost.py run --dry      selection + guard check only; no model load, no simulation
  python3 scripts/laws/e1_cost.py summary [--out var/e1/cost.jsonl]
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = Path(os.environ.get("E1_OUT", str(ROOT / "var" / "e1")))
N_COMBOS, TSEED, SSEED, ARMS, TAG = 20, 10, 0, ("A", "B", "C"), "final"
COST_SALT = "E1-cost"


def final_combos():
    return [tuple(k) for k in json.load(open(OUTDIR / "sets.json"))["final"]]


def select(W):
    """-> [(ci, combo)] : the 20 combinations with the smallest SHA-256(COST_SALT|key); ci = index in the full list."""
    h = lambda k: hashlib.sha256((COST_SALT + "|" + "|".join(k)).encode()).hexdigest()
    return sorted(((ci, k) for ci, k in enumerate(W)), key=lambda x: h(x[1]))[:N_COMBOS]


# ---- uncontended guard -------------------------------------------------------------------------------------------
def _procs():
    """-> {pid: (cpu_ticks, cmdline)} for every readable process."""
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            st = open(f"/proc/{p}/stat").read(); f = st[st.rindex(")") + 2:].split()
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
            out[int(p)] = (int(f[11]) + int(f[12]), cmd)
        except (OSError, ValueError, IndexError):
            pass
    return out


def _descendants(root):
    par = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                st = open(f"/proc/{p}/stat").read(); par[int(p)] = int(st[st.rindex(")") + 2:].split()[1])
            except (OSError, ValueError, IndexError):
                pass
    out, todo = set(), [root]
    while todo:
        x = todo.pop()
        for c, pp in par.items():
            if pp == x and c not in out:
                out.add(c); todo.append(c)
    return out


def other_cpu(a, b, me=None):
    """CPU ticks used by processes other than `me` between snapshots a and b -> (total, [(pid, ticks, cmd)])."""
    me = me or os.getpid(); tot = 0; busy = []
    own = _descendants(me)  # the search's own law-sim child (Rust) is part of the measured work, not contention
    for pid, (t, cmd) in b.items():
        if pid == me or pid in own or pid not in a:
            continue
        d = t - a[pid][0]
        if d > 0:
            tot += d; busy.append((pid, d, cmd[:120]))
    return tot, sorted(busy, key=lambda x: -x[1])


def guard(max_load, window=3.0):
    """-> (ok, info). Not ok if load1 > max_load, any other python process used CPU (>2% of a core),
    or any other process used > 20% of a core over `window` seconds."""
    hz = os.sysconf("SC_CLK_TCK"); a = _procs(); time.sleep(window); b = _procs(); _, busy = other_cpu(a, b)
    load1 = os.getloadavg()[0]
    py = [(pid, round(100 * d / hz / window, 1), cmd) for pid, d, cmd in busy if "python" in cmd and d / hz / window > 0.02]
    heavy = [(pid, round(100 * d / hz / window, 1), cmd) for pid, d, cmd in busy if d / hz / window > 0.20]
    py_all = [(pid, cmd[:120]) for pid, (_, cmd) in b.items() if pid != os.getpid() and "python" in cmd and "e1_run.py" in cmd]
    reasons = []
    if load1 > max_load:
        reasons.append(f"load1 {load1:.2f} > {max_load}")
    if py:
        reasons.append(f"other python processes using CPU: {py}")
    if heavy:
        reasons.append(f"processes above 20% of a core: {heavy}")
    if py_all:
        reasons.append(f"e1_run.py processes present: {py_all}")
    return not reasons, {"load1": round(load1, 2), "loadavg": [round(x, 2) for x in os.getloadavg()], "reasons": reasons}


# ---- run ---------------------------------------------------------------------------------------------------------
def run(out, max_load, dry):
    W = final_combos(); sel = select(W)
    print(json.dumps({"rule": f"min SHA-256('{COST_SALT}|key') x{N_COMBOS}", "tseed": TSEED, "sseed": SSEED, "arms": ARMS,
                      "selection": [{"ci": ci, "combo": list(k)} for ci, k in sel]}, indent=1))
    ok, info = guard(max_load)
    print(json.dumps({"guard_ok": ok, **info}))
    if dry:
        print("DRY: no model load, no simulation"); return 0
    if not (OUTDIR / "pipeline_final.done").exists():
        print("REFUSED: var/e1/pipeline_final.done is absent (E1 final evaluation still running)"); return 2
    if not ok:
        print("REFUSED: machine is not uncontended:", "; ".join(info["reasons"])); return 2
    if Path(out).exists() and Path(out).stat().st_size > 0:
        print(f"REFUSED: {out} exists; the timing is one uninterrupted run. Move it aside to re-run."); return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import random
    import torch
    import e1_core as E
    import e1_run as R
    torch.set_num_threads(1)
    lib = E.Lib(); F = R.loadF(); M = {a: R.load(TAG, a, TSEED, lib) for a in ARMS}
    hz = os.sysconf("SC_CLK_TCK"); n_cont = 0
    with open(out, "w") as f:
        for ci, k in sel:
            want = dict(zip(E.KEYS, k))
            for arm in ARMS:
                rng = random.Random(7919 * SSEED + 104729 * ci + 13 * TSEED)
                a = _procs(); l0 = os.getloadavg()[0]; t0 = time.perf_counter()
                o = R.run_one(arm, M[arm], lib, want, rng, F, {})
                wall = time.perf_counter() - t0; b = _procs(); oth, busy = other_cpu(a, b)
                cont = oth / hz > 0.10 * wall; n_cont += cont
                row = {"set": "final", "arm": arm, "tseed": TSEED, "sseed": SSEED, "combo": list(k), "ci": ci, "wall_s": round(wall, 4),
                       "hit": o.get("hit"), "sims": o.get("sims"), "s_internal": round(o.get("s", float("nan")), 4),
                       "load1_before": round(l0, 2), "other_cpu_s": round(oth / hz, 3), "contended": bool(cont),
                       "top_other": busy[:2] if cont else []}
                f.write(json.dumps(row) + "\n"); f.flush(); print(arm, ci, row["wall_s"], "CONTENDED" if cont else "", flush=True)
    summary(out)
    if n_cont:
        print(f"WARNING: {n_cont} searches contended -> not valid for the cost judgement; re-run alone"); return 3
    return 0


def summary(out):
    rows = [json.loads(l) for l in open(out)]; res = {}
    for arm in ARMS:
        w = sorted(r["wall_s"] for r in rows if r["arm"] == arm)
        if w:
            res[arm] = {"n": len(w), "median_s": round(statistics.median(w), 3), "p90_s": round(w[min(len(w) - 1, int(0.9 * len(w)))], 3),
                        "contended": sum(r["contended"] for r in rows if r["arm"] == arm)}
    print(json.dumps(res)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--out", default=str(OUTDIR / "cost.jsonl"))
    ap.add_argument("--max-load", type=float, default=0.5)
    ap.add_argument("--dry", action="store_true", help="selection + guard check only; no model load, no simulation")
    a = ap.parse_args()
    sys.exit(run(a.out, a.max_load, a.dry) if a.cmd == "run" else (summary(a.out) and 0))
