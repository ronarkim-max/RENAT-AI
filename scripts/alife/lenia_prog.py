"""INT-XL (Lenia side): a small text language for Lenia "programs" that a code LLM can write, its parser/serializer,
execution through the in-repo numpy Lenia (scripts/alife/lenia.py: same grid, T, snapshots, descriptors, 625 cells)
and hindsight relabelling with the cell reached. Pattern mirrors scripts/laws/int1_data.py. numpy only, no downloads.

Text form (one line, fields joined by " ; ", fixed order dt, rule+, init):
  dt=0.1 ; rule=(1 (ring exp 10 1 0.5 0.2) (gauss 0.15 0.017)) ; rule=(0.4 (add (ring poly 6 1) (scale 0.5 (ring exp 13 0 1))) (step 0.3 0.04)) ; init=(noise 123456 19 0.6)

Grammar
  prog    := "dt=" NUM " ; " ("rule=" RULE " ; ")+ "init=" INIT          (1..3 rules)
  RULE    := "(" h KERNEL GROWTH ")"                  h in (0, 1]: weight of the rule's growth in the update
  KERNEL  := "(ring" CORE R p1 .. pk ")"               shell kernel: k in 1..4 concentric shells of radius R/k each,
                                                       peak weight p_i in [0,1] (sum > 0), integer R in 3..16 cells
           | "(add" KERNEL KERNEL ")"                  sum of two normalised kernels (multi-ring / multi-radius)
           | "(scale" c KERNEL ")"                     c in (0, 4]: relative weight inside an add
  CORE    := exp | poly | rect                         bump inside a shell: Lenia exp(4-1/(4x(1-x))*...), (4x(1-x))^4, box [1/4,3/4]
  GROWTH  := "(" FAM mu sigma ")"                      FAM gauss | poly | step; mu in [0.01,0.6], sigma in [0.001,0.2]
  INIT    := "(noise" seed side dens ")"               square patch of side cells (3..48) at the grid centre
           | "(disc" seed radius dens ")"              disc of radius cells (2..24) at the grid centre
             seed: int in [0, 2^32); value = U(0,1) * (U(0,1) < dens), dens in (0,1], from numpy default_rng(seed)
Update (A in [0,1], N=64 torus, T=200 steps, snapshots every 10, as lenia.py):
  U_i = K_i * A (FFT);  A <- clip(A + dt * sum_i h_i G_i(U_i) / sum_i h_i, 0, 1);  dt in [0.02, 0.5]
  G gauss: 2exp(-(U-mu)^2/(2 sigma^2))-1;  poly: 2 max(0, 1-(U-mu)^2/(9 sigma^2))^4-1;  step: +1 if |U-mu|<=sigma else -1
Expressiveness: every 6-d ALIFE genome maps to a 1-rule program (from_genome) that reproduces lenia.simulate
(ring exp 10 1 b2 b3, gauss mu sigma, dt 0.1, the genome's own init seed); `selftest` checks cell parity
(exact floats: must be 1.0; 4-digit text: < 1 because the cell map is chaotic in mu/sigma. Labels are always taken
from executing the text program itself, so rounding never mislabels a pair.)

  python3 scripts/alife/lenia_prog.py selftest [n]          round-trip on n random programs + genome parity
  python3 scripts/alife/lenia_prog.py gen OUT.jsonl n seed [mu_hi]  random programs -> execute -> hindsight cell labels
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lenia as L  # noqa: E402

N, T = L.N, L.T
CORES = ("exp", "poly", "rect")
FAMS = ("gauss", "poly", "step")
INITS = ("noise", "disc")
MAX_RULES, MAX_SHELLS, MAX_DEPTH = 3, 4, 4
SALT = "INTXL-2026-12"  # held-out cell split salt (PREREG-INTXL-draft)
TEST_FRAC = 0.3
_DIST = L._D * L.R  # torus distance from the origin, in cells
_yy, _xx = np.mgrid[:N, :N]


def fnum(v):
    return f"{float(v):.4g}"


def q(v):
    return float(fnum(v))


# ---------------------------------------------------------------- serializer / parser
def ser_kernel(k):
    if k[0] == "ring":
        return f"(ring {k[1]} {k[2]} " + " ".join(fnum(p) for p in k[3]) + ")"
    if k[0] == "add":
        return f"(add {ser_kernel(k[1])} {ser_kernel(k[2])})"
    return f"(scale {fnum(k[1])} {ser_kernel(k[2])})"


def ser(p):
    rules = [f"rule=({fnum(h)} {ser_kernel(k)} ({g[0]} {fnum(g[1])} {fnum(g[2])}))" for h, k, g in p["rules"]]
    s, seed, size, dens = p["init"]
    return " ; ".join([f"dt={fnum(p['dt'])}"] + rules + [f"init=({s} {seed} {size} {fnum(dens)})"])


def _tok(s):
    return s.replace("(", " ( ").replace(")", " ) ").split()


def _num(t, lo, hi, what):
    v = float(t)
    if not (lo <= v <= hi) or v != v:
        raise ValueError(what)
    return v


def _int(t, lo, hi, what):
    if not t.lstrip("-").isdigit():
        raise ValueError(what)
    v = int(t)
    if not lo <= v <= hi:
        raise ValueError(what)
    return v


def _parse_kernel(toks, pos, d):
    if d > MAX_DEPTH:
        raise ValueError("kernel too deep")
    if toks[pos] != "(":
        raise ValueError("kernel")
    op = toks[pos + 1]; pos += 2
    if op == "ring":
        core = toks[pos]
        if core not in CORES:
            raise ValueError("core")
        R = _int(toks[pos + 1], 3, 16, "R"); pos += 2; peaks = []
        while toks[pos] != ")":
            peaks.append(_num(toks[pos], 0, 1, "peak")); pos += 1
        if not 1 <= len(peaks) <= MAX_SHELLS or sum(peaks) <= 0:
            raise ValueError("peaks")
        return ("ring", core, R, tuple(peaks)), pos + 1
    if op == "add":
        a, pos = _parse_kernel(toks, pos, d + 1)
        b, pos = _parse_kernel(toks, pos, d + 1)
        k = ("add", a, b)
    elif op == "scale":
        c = _num(toks[pos], 1e-3, 4, "scale c")
        a, pos = _parse_kernel(toks, pos + 1, d + 1)
        k = ("scale", c, a)
    else:
        raise ValueError(f"kernel op {op}")
    if toks[pos] != ")":
        raise ValueError("kernel arity")
    return k, pos + 1


def _parse_rule(s):
    toks = _tok(s)
    if len(toks) < 3 or toks[0] != "(" or toks[-1] != ")":
        raise ValueError("rule")
    h = _num(toks[1], 1e-3, 1, "h")
    k, pos = _parse_kernel(toks, 2, 0)
    if toks[pos] != "(" or toks[pos + 1] not in FAMS or toks[pos + 4] != ")" or pos + 6 != len(toks):
        raise ValueError("growth")
    g = (toks[pos + 1], _num(toks[pos + 2], 0.01, 0.6, "mu"), _num(toks[pos + 3], 0.001, 0.2, "sigma"))
    return (h, k, g)


def parse(text):
    """text -> program dict, or raises ValueError (any malformed or out-of-range program)."""
    try:
        parts = [x.strip() for x in text.strip().split(" ; ")]
        kv = [x.split("=", 1) for x in parts]
        if any(len(x) != 2 for x in kv) or kv[0][0] != "dt" or kv[-1][0] != "init":
            raise ValueError("fields")
        if any(k != "rule" for k, _ in kv[1:-1]) or not 1 <= len(kv) - 2 <= MAX_RULES:
            raise ValueError("rules")
        dt = _num(kv[0][1], 0.02, 0.5, "dt")
        rules = [_parse_rule(v) for _, v in kv[1:-1]]
        it = _tok(kv[-1][1])
        if len(it) != 6 or it[0] != "(" or it[-1] != ")" or it[1] not in INITS:
            raise ValueError("init")
        seed = _int(it[2], 0, 2 ** 32 - 1, "seed")
        size = _int(it[3], 3, 48, "side") if it[1] == "noise" else _int(it[3], 2, 24, "radius")
        dens = _num(it[4], 1e-3, 1, "dens")
        return {"dt": dt, "rules": rules, "init": (it[1], seed, size, dens)}
    except (IndexError, KeyError) as e:
        raise ValueError(f"truncated: {e}")


def canon(p):
    return parse(ser(p))


# ---------------------------------------------------------------- execution
def kernel_array(k):
    """Kernel tree -> (N,N) non-negative array with unit sum."""
    if k[0] == "ring":
        _, core, R, peaks = k
        r = _DIST / R; n = len(peaks); K = np.zeros((N, N))
        for i, p in enumerate(peaks):
            loc = r * n - i
            inside = (loc >= 0) & (loc < 1) & (r < 1)
            x = np.clip(loc, 0, 1)
            if core == "exp":
                b = np.exp(4 - 1 / np.maximum(x * (1 - x), 1e-9))
            elif core == "poly":
                b = (4 * x * (1 - x)) ** 4
            else:
                b = ((x >= 0.25) & (x <= 0.75)).astype(float)
            K += p * np.where(inside, b, 0.0)
    elif k[0] == "add":
        K = kernel_array(k[1]) + kernel_array(k[2])
    else:
        return k[1] * kernel_array(k[2])  # unit-sum kernel times c: keeps the weight for an enclosing add
    s = K.sum()
    if s <= 0:
        raise ValueError("empty kernel (all shells outside the grid)")
    return K / s


def _kernel_unit(k):
    K = kernel_array(k)
    return K / K.sum()


def init_array(init):
    s, seed, size, dens = init
    rng = np.random.default_rng(seed); A = np.zeros((N, N))
    if s == "noise":
        o = (N - size) // 2
        A[o:o + size, o:o + size] = rng.random((size, size)) * (rng.random((size, size)) < dens)
    else:
        d = np.sqrt((_yy - N // 2) ** 2 + (_xx - N // 2) ** 2) <= size
        A[d] = (rng.random((N, N)) * (rng.random((N, N)) < dens))[d]
    return A


def simulate(progs, record_every=10):
    """Batch of program dicts -> snapshots [(t, A(B,N,N))], same contract as lenia.simulate."""
    B, M = len(progs), max(len(p["rules"]) for p in progs)
    Kf = np.zeros((B, M, N, N // 2 + 1), complex)
    H, MU, SG, FAM = np.zeros((B, M)), np.full((B, M), 0.5), np.ones((B, M)), np.zeros((B, M), int)
    for b, p in enumerate(progs):
        for m, (h, k, g) in enumerate(p["rules"]):
            Kf[b, m] = np.fft.rfft2(_kernel_unit(k)); H[b, m] = h
            FAM[b, m], MU[b, m], SG[b, m] = FAMS.index(g[0]), g[1], g[2]
    Hn = (H / H.sum(1, keepdims=True))[..., None, None]
    DT = np.array([p["dt"] for p in progs])[:, None, None]
    MU, SG, FAM = MU[..., None, None], SG[..., None, None], FAM[..., None, None]
    fams = set(FAM.ravel().tolist())
    A = np.stack([init_array(p["init"]) for p in progs])
    snaps = [(0, A.copy())]
    for t in range(1, T + 1):
        U = np.fft.irfft2(np.fft.rfft2(A)[:, None] * Kf, s=(N, N))  # (B,M,N,N)
        d2 = (U - MU) ** 2; G = 0
        if 0 in fams:
            G = G + (FAM == 0) * (2 * np.exp(-d2 / (2 * SG ** 2)) - 1)
        if 1 in fams:
            G = G + (FAM == 1) * (2 * np.maximum(0, 1 - d2 / (9 * SG ** 2)) ** 4 - 1)
        if 2 in fams:
            G = G + (FAM == 2) * np.where(d2 <= SG ** 2, 1.0, -1.0)
        A = np.clip(A + DT * (Hn * G).sum(1), 0, 1)
        if t % record_every == 0:
            snaps.append((t, A.copy()))
    return snaps


def status(snaps, desc):
    """Per item: viable | dead | exploded | unstable (lenia.describe's viability, split by cause)."""
    ts = [t for t, _ in snaps]; iH = ts.index(T // 2)
    AH = snaps[iH][1]; mH = AH.mean(axis=(1, 2)); oH = (AH > 0.1).mean(axis=(1, 2))
    out = []
    for i in range(len(desc["viable"])):
        if desc["viable"][i]:
            out.append("viable")
        elif desc["mass"][i] <= 1e-3 or mH[i] <= 1e-3:
            out.append("dead")
        elif desc["occ"][i] >= 0.6 or oH[i] >= 0.6:
            out.append("exploded")
        else:
            out.append("unstable")
    return out


def runnable(p):
    try:
        for _, k, _ in p["rules"]:
            kernel_array(k)
        return True
    except ValueError:
        return False


def execute(progs, batch=50):
    """Programs -> list of (cell tuple or None, status, descriptor dict). Hindsight label = cell reached.
    A parsed program whose kernel is empty on the 64-grid gets status 'invalid' and is not simulated."""
    ok = [i for i, p in enumerate(progs) if runnable(p)]
    res = [(None, "invalid", None)] * len(progs)
    for i in range(0, len(ok), batch):
        idx = ok[i:i + batch]; snaps = simulate([progs[j] for j in idx]); d = L.describe(snaps)
        for j, c, s in zip(range(len(idx)), L.cells(d), status(snaps, d)):
            res[idx[j]] = (c, s, {k: float(d[k][j]) for k in ("occ", "speed", "cv", "ncomp", "mass")})
    return res


# ---------------------------------------------------------------- genome bridge, prompts, split
def from_genome(g, exact=False):
    """6-d ALIFE genome -> equivalent 1-rule program (the genome's own init seed). exact=True keeps full-precision
    floats (executor parity); the default is the text form at 4 significant digits (what an LLM writes)."""
    g = np.clip(np.asarray(g, float), 0, 1)
    mu, sigma, b2, b3, dens, size = [float(x) for x in L.phys(g)]
    seed = int(np.round(g * 1e6).astype(np.int64).sum()) % (2 ** 32)
    side = max(3, int(round(size * N)))
    return (lambda p: p if exact else canon(p))({"dt": L.DT, "rules": [(1.0, ("ring", "exp", L.R, (1.0, b2, b3)), ("gauss", mu, sigma))],
                  "init": ("noise", seed, side, dens)})


def cell_key(c):
    return "-".join(str(x) for x in c)


def split(c):
    """Held-out cell split: SHA-256(SALT | occ-speed-cv-ncomp) -> 'test' (TEST_FRAC) or 'train'."""
    hx = hashlib.sha256((SALT + "|" + cell_key(c)).encode()).hexdigest()
    return "test" if int(hx[:8], 16) / 2 ** 32 < TEST_FRAC else "train"


def prompt(c):
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(L.EDGES, c)) + "\nlenia:"


# ---------------------------------------------------------------- random programs (data generation prior)
def _rand_ring(r):
    n = int(r.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.3, 0.1]))
    peaks = [q(x) for x in r.random(n)]
    if sum(peaks) <= 0:
        peaks[0] = 1.0
    if r.random() < 0.5:
        peaks[int(r.integers(n))] = 1.0
    return ("ring", str(r.choice(CORES, p=[0.6, 0.25, 0.15])), int(r.integers(4, 17)), tuple(peaks))


def _rand_kernel(r):
    if r.random() < 0.2:
        a, b = _rand_ring(r), _rand_ring(r)
        if r.random() < 0.5:
            b = ("scale", q(np.exp(r.uniform(np.log(0.25), np.log(4)))), b)
        return ("add", a, b)
    return _rand_ring(r)


def random_prog(r, mu_hi=0.45):
    nr = int(r.choice([1, 2, 3], p=[0.6, 0.3, 0.1])); rules = []
    for m in range(nr):
        fam = str(r.choice(FAMS, p=[0.6, 0.25, 0.15]))
        mu = q(r.uniform(0.05, mu_hi)); sg = q(np.exp(r.uniform(np.log(0.003), np.log(0.08))))
        rules.append((1.0 if m == 0 else q(r.uniform(0.1, 1)), _rand_kernel(r), (fam, mu, sg)))
    dt = q(r.choice([0.05, 0.1, 0.2]) if r.random() < 0.7 else r.uniform(0.02, 0.5))
    if r.random() < 0.7:
        init = ("noise", int(r.integers(2 ** 32)), int(r.integers(6, 33)), q(r.uniform(0.2, 1)))
    else:
        init = ("disc", int(r.integers(2 ** 32)), int(r.integers(3, 17)), q(r.uniform(0.2, 1)))
    return canon({"dt": dt, "rules": rules, "init": init})


# ---------------------------------------------------------------- commands
def selftest(n=500, ngen=60):
    r = np.random.default_rng(1); bad_rt = 0; lens = []
    for _ in range(n):
        p = random_prog(r); s = ser(p); lens.append(len(s))
        bad_rt += parse(s) != p or ser(parse(s)) != s
    for bad in ["dt=0.1 ; init=(noise 1 10 0.5)", "dt=0.1 ; rule=(1 (ring exp 40 1) (gauss 0.1 0.01)) ; init=(noise 1 10 0.5)",
                "dt=0.1 ; rule=(1 (ring exp 10 1) (wave 0.1 0.01)) ; init=(noise 1 10 0.5)",
                "dt=0.1 ; rule=(1 (ring exp 10 1) (gauss 0.1 0.01) ; init=(noise 1 10 0.5)"]:
        try:
            parse(bad); bad_rt += 1
        except ValueError:
            pass
    G = np.random.default_rng(999).random((ngen, 6))
    d0 = L.describe(L.simulate(G)); c0 = L.cells(d0)
    c1 = [x[0] for x in execute([from_genome(g, exact=True) for g in G])]
    c2 = [x[0] for x in execute([from_genome(g) for g in G])]
    par = float(np.mean([a == b for a, b in zip(c0, c1)]))
    par_txt = float(np.mean([a == b for a, b in zip(c0, c2)]))
    out = {"roundtrip_n": n, "roundtrip_or_reject_errors": bad_rt, "genome_parity_n": ngen, "genome_cell_parity_exact": par,
           "genome_cell_parity_text4": par_txt,
           "mean_chars": round(float(np.mean(lens)), 1), "genome_prog_example": ser(from_genome(G[0]))}
    print(json.dumps(out, indent=1)); return out


def gen(out, n=200, seed=0, mu_hi=0.45):
    r = np.random.default_rng(seed); seen = set(); progs = []
    while len(progs) < n:
        p = random_prog(r, mu_hi); s = ser(p)
        if s not in seen:  # novelty rejection of exact duplicates
            seen.add(s); progs.append(p)
    t0, c0 = time.time(), time.process_time()
    res = execute(progs)
    wall, cpu = time.time() - t0, time.process_time() - c0
    st = {}; cellset = set(); split_n = {"train": 0, "test": 0}
    with open(out, "w") as f:
        for p, (c, s, d) in zip(progs, res):
            st[s] = st.get(s, 0) + 1
            row = {"prog": ser(p), "cell": list(c) if c else None, "status": s, "desc": d,
                   "split": split(c) if c else None, "rules": len(p["rules"])}
            if c:
                cellset.add(c); split_n[row["split"]] += 1
            f.write(json.dumps(row) + "\n")
    chars = [len(ser(p)) for p in progs]
    summ = {"n": n, "seed": seed, "mu_hi": mu_hi, "wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "progs_per_cpu_s": round(n / cpu, 2),
            "status": st, "viable_frac": round(st.get("viable", 0) / n, 3), "distinct_cells": len(cellset),
            "distinct_cells_test": sum(split(c) == "test" for c in cellset), "viable_by_split": split_n,
            "mean_chars": round(float(np.mean(chars)), 1), "max_chars": max(chars),
            "est_tokens_mean": round(float(np.mean(chars)) / 3.5, 1),
            "prompt_chars": len(prompt((0, 0, 0, 0))),
            "viable_by_rules": {k: round(float(np.mean([s == "viable" for p, (_, s, _) in zip(progs, res) if len(p["rules"]) == k])), 3)
                                for k in (1, 2, 3) if any(len(p["rules"]) == k for p in progs)}}
    print(json.dumps(summ, indent=1)); return summ


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    elif cmd == "gen":
        gen(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200, int(sys.argv[4]) if len(sys.argv) > 4 else 0,
            float(sys.argv[5]) if len(sys.argv) > 5 else 0.45)
