"""R12 (EXPLORATORY, dev data only) — robust second stage after K's first hit (research/genesis/robust-2026-12-18/PLAN-R12.md).

  nice -n 19 python3 -I scripts/laws/r12.py pilot --tag pilot1 --seeds 100,101 [--cap-cpu-h 0.5]
  nice -n 19 python3 -I scripts/laws/r12.py main  --tag main1  --seeds 0,...,9  [--cap-cpu-h 2.5]   (resumable)

Targets: P2-S1 exploratory 48 (var/p2/stage1/targets.json, already-used dev set). S_ext / S_inv / S_new are never read
(sealed-path guard below raises on any var/p2/sealed path).
Arms (budget 300 sims per (target, seed); stage-1 K shared, it is deterministic for a seed so K/KM/KW/KDC/KDC-rand have
the SAME first hit x* and the same stage-1 sims; a second-stage arm's sims = stage-1 sims + its own stage-2 sims):
  K         KC1/P2-S1 K exactly (first hit reported)
  KR        KC1 KR exactly (margin-padded hinge 0.02, continues after the first hit); box extension defined in Dm_box()
  KM        stage 2: CMA (pycma, sigma0 = 0.05, K coordinates) on the nominal hinge D only; report es.mean if hit else x*
  KW        stage 2: CMA on f = max(D(x), max_j D(x*(1+delta*s_j))) + lam * #failed (m sign vectors per generation, common
            random numbers; worst vector carried to the next generation when m >= 2; candidates with D > 0 are not
            perturbed: f = D + lam*m); report es.mean if hit, else the stage-2 hit that passed all its sampled
            perturbations with the largest descriptor margin, else x*
  KDC       stage 2: Lp-Adaptation (reference implementation r12_lp.lp_ref, see VALIDATION-LP.md) in u = log|c| (signs fixed,
            |c| < 1e-9 frozen), p = inf, oracle = D == 0, start x*; report the final-stage centre if hit else x*
  KDC-rand  stage 2: uniform samples in u* +- h (log box); report the hit closest (L_inf) to the coordinate-wise median of
            the hit samples, else x*
Training sign vectors use random.Random("r12-train|seed|gen") and never equal a judge vector (redrawn; counted).
Verification (separate budget, on every reported law; identical for all arms): KC1 profile (judge = random.Random(seed),
+-1% x4; +-0.5% / +-2% x4) with the perturbed D values; diagnostics: 16 random +-1% vertices, 8 Gaussian directions
(scaled to max |g_i| = 1), single-constant +-1% (2n), and for constants that fail a single-constant test the 1-D section
width in log c_i (bisection, tol 1e-3, capped at log(1.01) - log(0.99) per side).
"""
import argparse
import builtins
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_stage1 as P  # noqa: E402
from p2_stage1 import E, CFG, Run, consts, set_consts, param_map, D_of  # noqa: E402
from eval_restructure import signed as er_signed, margin as er_margin  # noqa: E402
from int1_data import ser  # noqa: E402
import r12_lp as LP  # noqa: E402

ROOT = E.ROOT
OUT = ROOT / "var/r12"
_open0 = builtins.open


def _guard(file, *a, **k):
    if "p2/sealed" in str(file).replace("\\", "/"):
        raise PermissionError(f"R12 must not read sealed sets: {file}")
    return _open0(file, *a, **k)


builtins.open = _guard


DEFAULT = {"budget": 300, "kw": {"m": 2, "delta": 0.015, "lam": 0.01, "sigma": 0.05},
           "kdc": {"r0": 0.02, "sched": [[0.35, 1.0]], "num_last": 0.5}, "kdcr": {"h": 0.03}, "kr_margin": 0.02}
J = math.log(1.01) - math.log(0.99)  # judge box width in log space (0.0200007)


# ---------------- CPU of the Rust child ----------------
def rust_cpu():
    p = P.invent._PROC
    if p is None or p.poll() is not None:
        return None, None
    try:
        f = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()
        return p.pid, (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except OSError:
        return None, None


class Meter:
    def __init__(self):
        self.c0 = time.process_time(); self.t0 = time.time(); self.pid0, self.r0 = rust_cpu()

    def read(self):
        pid, r = rust_cpu(); py = time.process_time() - self.c0
        rs = (r - self.r0) if (pid is not None and pid == self.pid0) else (r if pid is not None else 0.0)
        return {"wall_s": round(time.time() - self.t0, 3), "cpu_py_s": round(py, 3), "cpu_rust_s": round(rs or 0.0, 3),
                "cpu_total_s": round(py + (rs or 0.0), 3)}


# ---------------- coordinates ----------------
class UMap:
    """u = log|c| for |c| >= 1e-9 (sign fixed), others frozen. law(u) clips to K's bounds (same as K)."""

    def __init__(self, law):
        self.law = law; v0, sc, lo, hi = param_map(law); self.v0, self.sc, self.lo, self.hi = v0, sc, lo, hi
        self.act = np.abs(v0) >= 1e-9; self.sign = np.sign(v0); self.u0 = np.log(np.abs(v0[self.act]))
        self.n = int(self.act.sum())

    def vals(self, u):
        v = self.v0.copy(); v[self.act] = self.sign[self.act] * np.exp(u); return np.clip(v, self.lo, self.hi)

    def law_u(self, u):
        return set_consts(self.law, self.vals(u))


def hit_of(d, k):
    return d is not None and D_of(d, k) == 0.0


def judge_vectors(n_all, seed):
    rng = random.Random(seed)
    return {tuple(rng.choice([-1, 1]) for _ in range(n_all)) for _ in range(CFG["perturb_n"])}


def train_signs(n_all, seed, gen, m, banned, stats):
    rng = random.Random(f"r12-train|{seed}|{gen}"); out = []
    tries = 0
    while len(out) < m and tries < 1000:
        s = tuple(rng.choice([-1, 1]) for _ in range(n_all)); tries += 1
        if s in banned:
            stats["train_vec_redrawn_judge"] = stats.get("train_vec_redrawn_judge", 0) + 1; continue
        out.append(s)
    return out


# ---------------- KR box extension (fixed before the run; not exercised on dev, which has no box) ----------------
def Dm_box(d, k, box, m):
    """KR padded objective for S_ext-type targets: sum_a max(0, s_a + m) over the six categories (KC1 KR) PLUS, for every
    box constraint dim -> (lo, hi): max(0, lo + m - x) for a finite lo and max(0, x - (hi - m)) for a finite hi."""
    out = sum(max(0.0, v + m) for v in er_signed(d, k).values())
    for dim, (lo, hi) in (box or {}).items():
        x = d[int(dim)]
        if lo is not None:
            out += max(0.0, lo + m - x)
        if hi is not None:
            out += max(0.0, x - (hi - m))
    return out


# ---------------- stage-2 arms ----------------
def cma_stage2(run2, Lstar, seed, objective, stats, sigma):
    import cma
    v0, sc, lo, hi = param_map(Lstar); n = len(v0)
    es = cma.CMAEvolutionStrategy(np.zeros(n), sigma, {"seed": seed * 100 + 7, "verbose": -9, "CMA_stds": np.ones(n)})
    mk = lambda x: set_consts(Lstar, np.clip(v0 + sc * x, lo, hi))  # noqa: E731
    gen = 0
    while not es.stop() and run2.left() > 1:
        X = es.ask(); fs = []
        for x in X:
            f = objective(mk, x, gen)
            if f is None:
                break
            fs.append(f)
        gen += 1; stats["gens"] = gen
        if len(fs) < len(X):
            break
        es.tell(X, fs)
    return es, mk


def arm_KM(run2, k, Lstar, seed, cfg, stats):
    def obj(mk, x, gen):
        if run2.left() <= 1:
            return None
        return run2.eval(mk(x), "km")[0]
    es, mk = cma_stage2(run2, Lstar, seed, obj, stats, cfg["kw"]["sigma"])
    Lm = mk(es.mean); D, d, _ = run2.eval(Lm, "km-mean")
    return (Lm, d, "mean") if hit_of(d, k) else (Lstar, None, "xstar")


def arm_KW(run2, k, Lstar, seed, cfg, stats):
    c = cfg["kw"]; m, delta, lam = c["m"], c["delta"], c["lam"]; n_all = len(consts(Lstar))
    banned = judge_vectors(n_all, seed); state = {"gen": -1, "S": [], "worst": None, "worst_f": -1}; best = {"key": None}

    def obj(mk, x, gen):
        if gen != state["gen"]:
            S = train_signs(n_all, seed, gen, m, banned, stats)
            if m >= 2 and state["worst"] is not None:
                S = [state["worst"]] + S[: m - 1]
            state.update(gen=gen, S=S, worst=None, worst_f=-1, wcount={})
        if run2.left() <= 1:
            return None
        L = mk(x); D, d, _ = run2.eval(L, "kw")
        if d is None or D > 0:
            return (CFG["invalid_D"] if d is None else D) + lam * m
        v = np.array([cc for cc, _ in consts(L)]); worst = 0.0; fails = 0
        for s in state["S"]:
            if run2.left() <= 1:
                return None
            Dp, dp, _ = run2.eval(set_consts(L, v * (1 + delta * np.array(s))), "kw-p")
            Dp = CFG["invalid_D"] if dp is None else Dp; worst = max(worst, Dp); fails += Dp > 0
            if Dp > state["worst_f"]:
                state["worst_f"] = Dp; state["worst"] = s
        if fails == 0:
            key = er_margin(d, k)
            if best["key"] is None or key > best["key"]:
                best.update(key=key, law=L, d=d)
        return worst + lam * fails
    es, mk = cma_stage2(run2, Lstar, seed, obj, stats, c["sigma"])
    Lm = mk(es.mean); D, d, _ = run2.eval(Lm, "kw-mean")
    if hit_of(d, k):
        return Lm, d, "mean"
    if best["key"] is not None:
        return best["law"], best["d"], "allpass"
    return Lstar, None, "xstar"


def arm_KDC(run2, k, Lstar, seed, cfg, stats):
    c = cfg["kdc"]; U = UMap(Lstar)
    if U.n == 0:
        return Lstar, None, "xstar", {}

    def orc(u):
        if run2.left() <= 1:
            return False
        D, d, _ = run2.eval(U.law_u(u), "kdc"); return hit_of(d, k)
    res = LP.lp_ref(orc, U.u0, c["r0"], [tuple(x) for x in c["sched"]], run2.left() - 1, p=math.inf,
                    seed=seed * 1000 + 17, num_last=c["num_last"])
    info = {"stages": [{kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in st.items() if kk != "centre"} for st in res["stages"]],
            "n_u": U.n, "robust_box_vol": J ** U.n, "centre_shift_linf": float(np.max(np.abs(res["centre"] - U.u0))),
            "n_acc": int(len(res["acc_pts"]))}
    if res["stages"]:
        ve = res["stages"][-1]["vol_est"]; info["vol_ratio_to_robust_box"] = (ve / J ** U.n) if ve is not None else None
    Lc = U.law_u(res["centre"]); D, d, _ = run2.eval(Lc, "kdc-centre")
    if hit_of(d, k):
        return Lc, d, "centre", info
    return Lstar, None, "xstar", info


def arm_KDCR(run2, k, Lstar, seed, cfg, stats):
    U = UMap(Lstar); h = cfg["kdcr"]["h"]; gen = np.random.default_rng(seed * 1000 + 29); H = []
    if U.n == 0:
        return Lstar, None, "xstar", {}
    while run2.left() > 0:
        u = U.u0 + gen.uniform(-h, h, U.n); D, d, _ = run2.eval(U.law_u(u), "kdcr")
        if hit_of(d, k):
            H.append((u, d))
    info = {"n_hits": len(H), "hit_frac": len(H) / max(1, run2.sims)}
    if not H:
        return Lstar, None, "xstar", info
    A = np.array([u for u, _ in H]); med = np.median(A, 0); j = int(np.argmin(np.max(np.abs(A - med), 1)))
    return U.law_u(A[j]), H[j][1], "closest-to-median", info


# ---------------- verification ----------------
def verify(law, k, seed, full=True):
    """KC1 profile exactly (judge = random.Random(seed) at +-1%) + diagnostics. Returns dict and sims used."""
    v0 = np.array([c for c, _ in consts(law)]); n = len(v0); sims = [0]; out = {}

    def ev(v):
        st, d = E.execute(set_consts(law, v)); sims[0] += 1
        return (CFG["invalid_D"] if d is None else D_of(d, k)), d
    keep = {}; Dj = []
    for rel in (0.005, 0.01, 0.02):
        rng = random.Random(seed * 1000 + int(rel * 1e4)) if rel != CFG["perturb_rel"] else random.Random(seed); kk = 0
        for _ in range(CFG["perturb_n"]):
            v = v0 * (1 + rel * np.array([rng.choice([-1, 1]) for _ in v0])); D, d = ev(v); kk += D == 0.0
            if rel == 0.01:
                Dj.append(round(D, 5))
        keep[str(rel)] = kk
    out.update(keep_of_4=keep, robust_1pct=keep["0.01"] == CFG["perturb_n"], judge_D=Dj, judge_maxD=max(Dj))
    if full:
        rng = random.Random(f"r12-diag|{seed}"); vp = 0
        for _ in range(16):
            D, d = ev(v0 * (1 + 0.01 * np.array([rng.choice([-1, 1]) for _ in v0]))); vp += D == 0.0
        g = np.random.default_rng(seed * 7 + 3); gp = 0
        for _ in range(8):
            z = g.normal(size=n); z /= np.max(np.abs(z)); D, d = ev(v0 * (1 + 0.01 * z)); gp += D == 0.0
        out.update(vertex16_pass=vp, gauss8_pass=gp)
        single = []; width = {}
        roles = [r for _, r in consts(law)]
        for i in range(n):
            if abs(v0[i]) < 1e-9:
                single.append([True, True]); continue
            res = []
            for sgn in (-1, 1):
                v = v0.copy(); v[i] *= (1 + 0.01 * sgn); res.append(ev(v)[0] == 0.0)
            single.append(res)
            if not all(res):
                ext = []
                for sgn in (-1, 1):  # max feasible log-step on each side, capped at J
                    lo_, hi_ = 0.0, J
                    v = v0.copy(); v[i] = v0[i] * math.exp(sgn * hi_)
                    if ev(v)[0] == 0.0:
                        ext.append(hi_); continue
                    while hi_ - lo_ > 1e-3:
                        mid = (lo_ + hi_) / 2; v = v0.copy(); v[i] = v0[i] * math.exp(sgn * mid)
                        if ev(v)[0] == 0.0:
                            lo_ = mid
                        else:
                            hi_ = mid
                    ext.append(lo_)
                width[i] = {"down": round(ext[0], 4), "up": round(ext[1], 4), "width": round(ext[0] + ext[1], 4), "role": roles[i]}
        out.update(single=single, single_fail_idx=[i for i, s in enumerate(single) if not all(s)],
                   single_fail_roles=[roles[i] for i, s in enumerate(single) if not all(s)], section=width, n_consts=n,
                   roles=roles, all_single_pass=all(all(s) for s in single))
        out["min_section_width"] = min([w["width"] for w in width.values()], default=None)
    out["verify_sims"] = sims[0]
    return out


def lawinfo(L, d, k):
    return {"law": ser(L), "desc": None if d is None else [round(float(x), 6) for x in d],
            "D": None if d is None else round(D_of(d, k), 6), "margin": None if d is None else round(er_margin(d, k), 6)}


# ---------------- one unit = (target, seed): all arms ----------------
def run_unit(k, seed, SA, cfg, arms, variants, full_verify):
    rows = []; vcache = {}
    starts = [L for _, L in SA.starts(k, CFG["starts"])]

    def ver(L, d):
        key = ser(L)
        if key not in vcache:
            m = Meter(); vcache[key] = (verify(L, k, seed, full_verify), m.read())
            vcache[key][0]["verify_cost"] = vcache[key][1]
            return vcache[key][0], True
        return vcache[key][0], False
    # stage 1 (K)
    m1 = Meter(); run = Run(k, cfg["budget"]); st1 = {"gens": 0, "restarts": 0}; P.arm_K(run, starts, seed, st1); c1 = m1.read()
    hit = run.hit
    base = {"combo": list(k), "seed": seed, "stage1_sims": run.sims, "stage1_hit": hit is not None,
            "stage1_sims_to_hit": hit["sim"] if hit else None, "stage1_cost": c1, "loadavg": [round(x, 2) for x in os.getloadavg()]}
    if hit:
        Ls = hit["law"]; ds = np.asarray(hit["desc"])
    if "K" in arms:
        r = {**base, "arm": "K", "variant": "K", "sims": run.sims, "hit": hit is not None, "cost": c1}
        if hit:
            r["final"] = {**lawinfo(Ls, ds, k), "via": "xstar"}; r["verify"], r["verify_charged"] = ver(Ls, ds)
        rows.append(r)
    for arm, vname, vcfg in variants:
        if arm not in arms:
            continue
        c = json.loads(json.dumps(cfg)); [c[g].update(v) for g, v in vcfg.items()]
        r = {**base, "arm": arm, "variant": vname, "cfg": {g: c[g] for g in vcfg} if vcfg else None}
        if not hit:
            r.update(sims=run.sims, hit=False, cost={"wall_s": 0, "cpu_py_s": 0, "cpu_rust_s": 0, "cpu_total_s": 0}, stage2_sims=0)
            rows.append(r); continue
        m2 = Meter(); run2 = Run(k, cfg["budget"] - run.sims); st = {"gens": 0}; info = {}
        if arm == "KM":
            L, d, via = arm_KM(run2, k, Ls, seed, c, st)
        elif arm == "KW":
            L, d, via = arm_KW(run2, k, Ls, seed, c, st)
        elif arm == "KDC":
            L, d, via, info = arm_KDC(run2, k, Ls, seed, c, st)
        elif arm == "KDC-rand":
            L, d, via, info = arm_KDCR(run2, k, Ls, seed, c, st)
        if d is None:
            d = ds
        r.update(sims=run.sims + run2.sims, stage2_sims=run2.sims, hit=True, cost=m2.read(), opt=st, info=info,
                 final={**lawinfo(L, d, k), "via": via}, stage2_hits=int(sum(1 for x in run2.stream if x == 0.0)),
                 stage2_hit_frac=round(sum(1 for x in run2.stream if x == 0.0) / max(1, run2.sims), 4))
        r["verify"], r["verify_charged"] = ver(L, d); rows.append(r)
    if "KR" in arms:
        import kc1
        m3 = Meter(); runR = Run(k, cfg["budget"]); st = {"gens": 0, "restarts": 0}; b = kc1.arm_KR(runR, starts, seed, st)
        r = {**base, "arm": "KR", "variant": "KR", "sims": runR.sims, "hit": runR.hit is not None, "cost": m3.read(), "opt": st}
        if runR.hit:
            L, d, via = (b["law"], np.asarray(b["desc"]), "padded-best") if b["Dm"] is not None else (runR.hit["law"], np.asarray(runR.hit["desc"]), "first")
            r["final"] = {**lawinfo(L, d, k), "via": via, "padded_D": b.get("Dm"), "padded_done_sim": b.get("done")}
            r["verify"], r["verify_charged"] = ver(L, d)
        rows.append(r)
    return rows


PILOT_VARIANTS = ([("KW", f"KW m{m} d{dl}", {"kw": {"m": m, "delta": dl}}) for m in (1, 2) for dl in (0.012, 0.015, 0.02)]
                  + [("KM", "KM", {})]
                  + [("KDC", f"KDC r{r0} {sn}", {"kdc": {"r0": r0, "sched": sc}}) for r0 in (0.01, 0.03)
                     for sn, sc in (("S35", [[0.35, 1.0]]), ("S35-10", [[0.35, 0.6], [0.1, 0.4]]), ("S10-35", [[0.1, 0.4], [0.35, 0.6]]))]
                  + [("KDC-rand", f"KDCr h{h}", {"kdcr": {"h": h}}) for h in (0.02, 0.03)])


def main(a):
    import kc1  # noqa: F401  (KR; kc1 installs its own sealed-path guard too)
    builtins.open = _guard
    T = P.load_targets()
    T = T[: a.targets] if a.targets else T
    cfg = json.loads(json.dumps(DEFAULT))
    if a.config:
        for g, v in json.loads(Path(a.config).read_text()).items():
            cfg[g].update(v) if isinstance(cfg.get(g), dict) else cfg.__setitem__(g, v)
    if a.cmd == "pilot":
        arms = ["K", "KM", "KW", "KDC", "KDC-rand"]; variants = PILOT_VARIANTS; full = True
    else:
        arms = a.arms.split(","); variants = [(x, x, {}) for x in ("KM", "KW", "KDC", "KDC-rand")]; full = True
    d = OUT / a.tag; d.mkdir(parents=True, exist_ok=True); rows_p = d / "rows.jsonl"; done = set(); spent = 0.0
    if rows_p.exists():
        for line in open(rows_p):
            r = json.loads(line); done.add((tuple(r["combo"]), r["seed"]))
            spent += (r["cost"]["cpu_total_s"] or 0) + (r.get("verify", {}).get("verify_cost", {}).get("cpu_total_s", 0) if r.get("verify_charged") else 0)
            if r["arm"] == "K":
                pass
    seeds = [int(s) for s in a.seeds.split(",")]
    ts = time.time(); lib = E.Lib(); SA = P.StartArchive(lib)
    import cma
    meta = {"cmd": a.cmd, "cfg": cfg, "arms": arms, "variants": [v[1] for v in variants], "seeds": seeds, "targets": len(T),
            "python": sys.version.split()[0], "cma": cma.__version__, "pid": os.getpid(), "nice": os.nice(0),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "resumed_units": len(done), "spent_cpu_s_before": round(spent, 1),
            "rust_bin_sha256": hashlib.sha256(open(ROOT / "rust/renat-core/target/release/renat", "rb").read()).hexdigest(),
            "setup_s": round(time.time() - ts, 1), "cap_cpu_h": a.cap_cpu_h}
    (d / f"meta-{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    with open(rows_p, "a") as f:
        for seed in seeds:
            for k in T:
                if (k, seed) in done:
                    continue
                if spent / 3600 >= a.cap_cpu_h:
                    (d / "STOPPED-CAP.json").write_text(json.dumps({"spent_cpu_h": spent / 3600, "t": time.strftime("%H:%M:%S")}))
                    print("CPU cap reached; stopping", flush=True); return
                rows = run_unit(k, seed, SA, cfg, arms, variants, full)
                for r in rows:
                    spent += (r["cost"]["cpu_total_s"] or 0) + (r["verify"]["verify_cost"]["cpu_total_s"] if r.get("verify_charged") else 0)
                    f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
                f.flush()
                print(json.dumps({"seed": seed, "k": "|".join(k)[:40], "hit": rows[0].get("stage1_hit"),
                                  "rob": {r["variant"]: r.get("verify", {}).get("robust_1pct") for r in rows},
                                  "spent_cpu_h": round(spent / 3600, 4)}), flush=True)
    (d / "DONE.json").write_text(json.dumps({"spent_cpu_h": spent / 3600, "t": time.strftime("%Y-%m-%d %H:%M:%S")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pilot", "main"]); ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="0"); ap.add_argument("--targets", type=int, default=0)
    ap.add_argument("--arms", default="K,KR,KM,KW,KDC,KDC-rand"); ap.add_argument("--config", default="")
    ap.add_argument("--cap-cpu-h", type=float, default=0.5)
    main(ap.parse_args())
