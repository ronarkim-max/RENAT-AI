"""KC1 — confirmatory test of K (near-miss constant optimisation) on S_new (research/genesis/kc1-2026-12-18/PREREG-KC1.md).

  nice -n 19 python scripts/laws/kc1.py run --tag T --set snew  [--seeds 0,1,2,3,4] [--arms A,K,A+K,LK,X,KR]
  nice -n 19 python scripts/laws/kc1.py run --tag pilot --set p2s1dev --targets 6 --seeds 0     (pre-prereg pilot, dev only)

Arms (equal search budget 300 Rust law-sim calls per (target, arm, seed); PREREG §3):
  A    logged replica of E1 arm A (grow; p2_stage1.arm_A), dev3 model A-s{seed % 3}, search RNG = seed, budget 300
  K    = P2-S1 K exactly: 3 nearest distinct laws of the E1 training archive (continuous hinge), CMA-ES on constants
  A+K  = P2-S1 A+K exactly: A 100 sims, then K on A's 3 nearest distinct near-misses (200)
  LK   lookup-nearest + K: only the single nearest training-archive law; CMA restarts on that law (no multi-start)
  X    external optimiser (reuse): scipy.optimize.least_squares (TRF, 2-point finite differences) on the per-attribute
       hinge residual vector, same 3 starts / cycling / bounds / scaling as K
  KR   K with a margin-padded objective sum_a max(0, s_a + 0.02); does not stop at the first hit, stops when every
       attribute is >= 0.02 inside or the budget is used; the reported (final) law = the hit with the smallest padded D
Verification (every hit / final law, counted separately from the search budget): +-1% x4 (P2-S1 definition; robust hit
= 4/4), plus +-0.5% x4 and +-2% x4 (robustness profile).
CPU accounting fix (RESULTS-P2S1 §2): cpu_total_s = Python process CPU + the persistent Rust law-sim child's CPU
(/proc/<pid>/stat utime+stime delta). Load average logged at row start and end.
Sealed-set guard: S_ext (var/p2/sealed/s-ext*) is never read. S_new is read once per process from p2-sets.json only
after `p2_sets.py verify` matches and only the S_new list is kept; the opening is recorded in var/p2/kc1/OPENED-S_new.json.
"""
import argparse
import builtins
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_stage1 as P  # noqa: E402  (installs its own guard; replaced below)
from p2_stage1 import E, CFG, Run, consts, set_consts, param_map, cma_fit, const_maker, _cycle, D_of  # noqa: E402
from eval_restructure import signed as er_signed, margin as er_margin  # noqa: E402
from int1_data import ser  # noqa: E402
from genesis import invent, law_task  # noqa: E402

ROOT = E.ROOT
OUT = ROOT / "var/p2/kc1"
ARMS = ["A", "K", "A+K", "LK", "X", "KR"]
KC = {"budget": 300, "a_phase": 100, "x_diff_step": None, "kr_margin": 0.02, "perturb_profile": [0.005, 0.01, 0.02],
      "a_model": "dev3 A-s{seed%3}"}
SEALED_P2 = "p2/sealed/p2-sets.json"
_allow = {"p2": False}
_open0 = P._open


def _guard(file, *a, **k):
    f = str(file).replace("\\", "/")
    if "p2/sealed" in f:
        if "s-ext" in f:
            raise PermissionError(f"KC1 must not read S_ext: {file}")
        if not (_allow["p2"] and f.endswith(SEALED_P2)):
            raise PermissionError(f"KC1 sealed read outside the S_new opening: {file}")
    return _open0(file, *a, **k)


builtins.open = _guard


# ---------------- CPU of the Rust child ----------------
def rust_cpu():
    p = invent._PROC
    if p is None or p.poll() is not None:
        return None, None
    try:
        f = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()
        return p.pid, (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except OSError:
        return None, None


# ---------------- A model per seed (3 trained models; search RNG = seed) ----------------
_load_A0 = P.load_A
P.load_A = lambda lib, seed: _load_A0(lib, seed % 3)


class _Stop(Exception):
    pass


def arm_LK(run, starts, seed, stats):
    _cycle(run, starts[:1], lambda j, L0, cap: cma_fit(run, *const_maker(L0)[:1], const_maker(L0)[1],
                                                       np.ones(const_maker(L0)[1]), seed * 100 + j, cap, stats))


def arm_X(run, starts, seed, stats):
    """Reuse: scipy least_squares (TRF; Levenberg-Marquardt-type trust region, the constant optimiser family of
    Operon / Kommenda et al. 2020) on the hinge residual vector; finite-difference Jacobian costs simulations."""
    from scipy.optimize import least_squares
    k = run.k

    def one(j, L0, cap):
        v0, sc, lo, hi = param_map(L0); n = len(v0); xlo = (lo - v0) / sc; xhi = (hi - v0) / sc
        rng = np.random.default_rng(seed * 100 + j)
        x0 = np.zeros(n) if j < len(starts) else rng.normal(0, CFG["sigma0"], n)
        x0 = np.clip(x0, xlo + 1e-6, xhi - 1e-6); used0 = run.sims; cache = {}

        def fun(x):
            key = np.round(x, 12).tobytes()
            if key in cache:
                return cache[key]
            if run.hit is not None or run.left() <= 0 or run.sims - used0 >= cap:
                raise _Stop
            D, d, st = run.eval(set_consts(L0, np.clip(v0 + sc * x, lo, hi)), "lsq")
            r = np.full(6, CFG["invalid_D"]) if d is None else np.array([max(0.0, v) for v in er_signed(d, k).values()])
            cache[key] = r
            if run.hit is not None:
                raise _Stop
            return r
        try:
            res = least_squares(fun, x0, bounds=(xlo, xhi), method="trf", diff_step=KC["x_diff_step"], max_nfev=100000)
            stats.setdefault("lsq_status", []).append(int(res.status))
        except _Stop:
            stats.setdefault("lsq_status", []).append("stop")
        stats["restarts"] += 1
    _cycle(run, starts, one)


def arm_KR(run, starts, seed, stats):
    """CMA-ES on the margin-padded hinge; continues after the first raw hit (Run.hit = first D == 0)."""
    import cma
    k = run.k; m = KC["kr_margin"]; best = {"Dm": None}

    def Dm(d):
        return sum(max(0.0, v + m) for v in er_signed(d, k).values())

    def one(j, L0, cap):
        mk, n = const_maker(L0)
        es = cma.CMAEvolutionStrategy(np.zeros(n), CFG["sigma0"], {"seed": seed * 100 + j + 1, "verbose": -9, "CMA_stds": np.ones(n)})
        used0 = run.sims
        while not es.stop() and run.left() > 0 and run.sims - used0 < cap and best.get("done") is None:
            X = es.ask(); fs = []
            for x in X:
                if run.left() <= 0 or run.sims - used0 >= cap:
                    break
                L = mk(x); D, d, st = run.eval(L, "cmaR")
                f = CFG["invalid_D"] + 1 if d is None else Dm(d)
                if d is not None and D == 0.0 and (best["Dm"] is None or f < best["Dm"]):
                    best.update(Dm=f, law=L, desc=d.tolist(), sim=run.sims)
                fs.append(f)
                if d is not None and f == 0.0:
                    best["done"] = run.sims; break
            stats["gens"] += 1
            if len(fs) < len(X):
                break
            es.tell(X, fs)
        stats["restarts"] += 1
    j = 0
    while starts and run.left() > 0 and best.get("done") is None:
        rem = len(starts) - j if j < len(starts) else 1
        one(j, starts[j % len(starts)], max(1, run.left() // rem)); j += 1
    return best


def profile(law, k, seed):
    out = {}; v0 = np.array([c for c, _ in consts(law)]); sims = 0
    for rel in KC["perturb_profile"]:
        rng = random.Random(seed * 1000 + int(rel * 1e4)) if rel != CFG["perturb_rel"] else random.Random(seed); keep = 0
        for _ in range(CFG["perturb_n"]):
            v = v0 * (1 + rel * np.array([rng.choice([-1, 1]) for _ in v0]))
            st, d = E.execute(set_consts(law, v)); sims += 1; keep += d is not None and D_of(d, k) == 0.0
        out[str(rel)] = keep
    return {"keep_of_4": out, "robust_1pct": out[str(CFG["perturb_rel"])] == CFG["perturb_n"], "verify_sims": sims}


def lawinfo(L, desc, k):
    jl = json.loads(json.dumps(L))
    return {"law": ser(L), "law_json": jl, "desc": [round(x, 6) for x in desc], "D": round(D_of(desc, k), 6),
            "margin": round(er_margin(desc, k), 6), "signed": {a: round(v, 5) for a, v in er_signed(desc, k).items()},
            "complexity": P.complexity(L), "ops": P.ops_used(L),
            "grammar_v3": law_task.check_grammar(jl, law_task.ops_for(3)) is None}


def run_one(arm, k, seed, lib, SA, budget):
    la0 = os.getloadavg(); pid0, rc0 = rust_cpu()
    run = Run(k, budget); stats = {"gens": 0, "restarts": 0}; extra = {}; starts = []; final = None
    if arm in ("K", "LK", "X", "KR"):
        st_ = SA.starts(k, CFG["starts"]); starts = [L for _, L in st_]; extra["start_D"] = [round(D, 4) for D, _ in st_]
        extra["start_laws"] = [ser(L) for L in starts]
    if arm == "K":
        P.arm_K(run, starts, seed, stats)
    elif arm == "LK":
        arm_LK(run, starts, seed, stats)
    elif arm == "X":
        arm_X(run, starts, seed, stats)
    elif arm == "KR":
        b = arm_KR(run, starts, seed, stats)
        if b["Dm"] is not None:
            final = {"law": b["law"], "desc": b["desc"], "sim": b["sim"], "via": "cmaR", "padded_D": round(b["Dm"], 6), "padded_done_sim": b.get("done")}
    elif arm == "A":
        P.arm_A(run, lib, seed, budget, [])
    elif arm == "A+K":
        valid = []; P.arm_A(run, lib, seed, round(budget * KC["a_phase"] / KC["budget"]), valid); extra["a_phase_sims"] = run.sims
        if run.hit is None:
            nd = P.nearest_distinct(valid, CFG["starts"]); extra["start_laws"] = [ser(L) for L in nd]
            P.arm_K(run, nd, seed, stats)
    wall = time.time() - run.t0; cpu_py = time.process_time() - run.c0; pid1, rc1 = rust_cpu()
    rust_s = (rc1 - rc0) if (pid0 is not None and pid0 == pid1) else (rc1 if pid1 is not None else None)
    row = {"combo": list(k), "arm": arm, "seed": seed, "budget": budget, "hit": run.hit is not None, "sims": run.sims,
           "sims_to_hit": run.hit["sim"] if run.hit else None, "wall_s": round(wall, 3), "cpu_py_s": round(cpu_py, 3),
           "cpu_rust_s": None if rust_s is None else round(rust_s, 3), "cpu_total_s": None if rust_s is None else round(cpu_py + rust_s, 3),
           "rust_pid_changed": pid0 != pid1, "loadavg_start": [round(x, 2) for x in la0], "opt": stats, **extra}
    b = run.hit or run.best
    if b:
        row["best"] = {**lawinfo(b["law"], b["desc"], k), "sim": b["sim"], "via": b["via"]}
    if run.hit:
        row["hit_law"] = {**lawinfo(run.hit["law"], run.hit["desc"], k), "sim": run.hit["sim"], "via": run.hit["via"]}
        fl = final if (arm == "KR" and final) else {"law": run.hit["law"], "desc": run.hit["desc"], "sim": run.hit["sim"], "via": run.hit["via"]}
        row["final"] = {**lawinfo(fl["law"], fl["desc"], k), "sim": fl["sim"], **{kk: fl[kk] for kk in ("via", "padded_D", "padded_done_sim") if kk in fl}}
        row["final"]["verify"] = profile(fl["law"], k, seed)
        row["robust_hit"] = row["final"]["verify"]["robust_1pct"]
    else:
        row["robust_hit"] = False
    row["loadavg_end"] = [round(x, 2) for x in os.getloadavg()]
    return row, (np.array(run.stream, np.float32), np.array(run.tstamp, np.float32))


# ---------------- targets ----------------
def open_snew(tag):
    """One-time S_new opening (PREREG-KC1 §2): verify sha256, read only the S_new list, record the opening."""
    OUT.mkdir(parents=True, exist_ok=True); rec_p = OUT / "OPENED-S_new.json"
    if rec_p.exists():
        rec = json.loads(rec_p.read_text())
        if rec["tag"] != tag:
            sys.exit(f"S_new already opened for tag {rec['tag']}; refusing a second opening ({tag})")
    v = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "p2_sets.py"), "verify"], capture_output=True, text=True)
    ver = json.loads(v.stdout.strip().splitlines()[-1])
    if not ver.get("match") or ver["file_sha256"] != "53b4327180796f0f1130d9d020516bc426c874f0300f045178e7705c3852ced1":
        sys.exit(f"p2_sets verify mismatch: {ver}")
    _allow["p2"] = True
    try:
        S = json.loads(open(ROOT / "var" / SEALED_P2).read())["S_new"]
    finally:
        _allow["p2"] = False
    sha = hashlib.sha256(json.dumps(S, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert sha == "331814031da95c574b4a300a96589b70eaa989acc68f43e7b47cfdfd634b65e1", sha
    if not rec_p.exists():
        rec_p.write_text(json.dumps({"tag": tag, "opened": time.strftime("%Y-%m-%d %H:%M:%S"), "verify": ver, "S_new_sha256": sha,
                                     "n": len(S), "pid": os.getpid()}, indent=1))
    else:
        rec = json.loads(rec_p.read_text()); rec.setdefault("resumed", []).append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()})
        rec_p.write_text(json.dumps(rec, indent=1))
    return [tuple(x) for x in S]


def main_run(a):
    if a.set == "snew":
        T = open_snew(a.tag)
    else:
        T = P.load_targets()
    T = T[: a.targets] if a.targets else T
    KC["x_diff_step"] = a.x_diff_step
    tag_dir = OUT / a.tag; (tag_dir / "streams").mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    rows_p = tag_dir / f"rows-s{seeds[0]}.jsonl"; done = set()  # one file per process (no interleaved appends)
    for fp in tag_dir.glob("rows*.jsonl"):
        for line in open(fp):
            r = json.loads(line); done.add((tuple(r["combo"]), r["arm"], r["seed"]))
    assert all(x in ARMS for x in arms)
    ts = time.time(); lib = E.Lib(); SA = P.StartArchive(lib); SA.rows = [json.loads(l) for l in open(ROOT / "var/e1/data.jsonl")]
    if any(x.startswith("A") for x in arms):
        for sd in {s % 3 for s in seeds}:
            P.load_A(lib, sd)
    import cma
    import scipy
    meta = {"setup_s_outside_runs": round(time.time() - ts, 2), "cfg": CFG, "kc": KC, "arms": arms, "seeds": seeds, "set": a.set,
            "targets": len(T), "python": sys.version.split()[0], "cma": cma.__version__, "scipy": scipy.__version__, "pid": os.getpid(),
            "nice": os.nice(0), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "loadavg": os.getloadavg(),
            "rust_bin_sha256": hashlib.sha256(open(ROOT / "rust/renat-core/target/release/renat", "rb").read()).hexdigest()}
    (tag_dir / f"meta-{int(time.time())}-{os.getpid()}.json").write_text(json.dumps(meta, indent=1))
    with open(rows_p, "a") as f:
        for k in T:
            for seed in seeds:
                for arm in arms:
                    if (k, arm, seed) in done:
                        continue
                    row, stream = run_one(arm, k, seed, lib, SA, a.budget)
                    name = hashlib.sha1(f"{k}|{arm}|{seed}".encode()).hexdigest()[:12]
                    np.savez_compressed(tag_dir / "streams" / f"{name}.npz", D=stream[0], t=stream[1])
                    row["stream"] = f"streams/{name}.npz"; f.write(json.dumps(row) + "\n"); f.flush()
                    print(json.dumps({kk: row.get(kk) for kk in ("arm", "seed", "hit", "robust_hit", "sims", "sims_to_hit", "wall_s", "cpu_total_s")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--tag", required=True); ap.add_argument("--set", required=True, choices=["snew", "p2s1dev"])
    ap.add_argument("--arms", default=",".join(ARMS)); ap.add_argument("--seeds", default="0"); ap.add_argument("--budget", type=int, default=KC["budget"])
    ap.add_argument("--targets", type=int, default=0); ap.add_argument("--x-diff-step", type=float, default=0.05)
    main_run(ap.parse_args())
