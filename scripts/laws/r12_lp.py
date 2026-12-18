"""R12 (exploratory) — Lp-Adaptation access layer: isolated loader for the external Python port + a reference
re-implementation used ONLY as a validation comparator (research/genesis/robust-2026-12-18/PLAN-R12.md §2).

External code: github.com/lucaswo/Lp-adaption @ e31b3066e6e5f3e911a800a36aded0affa5a999a (MIT, 2022 Jurkschat/Woltmann),
cloned to /home/claude/ext/lp-adaption (never copied into this repository). Not integrated into genesis/.

Isolation measures applied by load_port() (all documented in VALIDATION-LP.md):
  * the port directory is APPENDED to sys.path (cannot shadow stdlib / our modules; its module names were checked);
  * MPLBACKEND=Agg before import (the port imports matplotlib.pyplot at module level);
  * the port calls warnings.filterwarnings('error') at import time (process-wide side effect) -> the filter list is
    saved before and restored after the import;
  * its LpBall sampler draws from a fresh unseeded np.random.default_rng() per call -> replaced by the SAME algorithm
    drawing from a per-run seeded Generator (RNG source only; formula unchanged), so runs are reproducible;
  * every call runs with plotting=False and stdout captured (the port prints progress).
"""
import contextlib
import io
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np

PORT_DIR = Path(os.environ.get("LP_PORT_DIR", "/home/claude/ext/lp-adaption/Lp-Adaption"))
PORT_SHA = "e31b3066e6e5f3e911a800a36aded0affa5a999a"
_PORT = {}


def load_port():
    if _PORT:
        return _PORT["LA"]
    os.environ.setdefault("MPLBACKEND", "Agg")
    for name in ("LpAdaption", "DefaultOptions", "OptionHandler", "Lowner", "LpBallSampling", "PlotData", "Vol_lp"):
        assert name not in sys.modules, f"module name clash: {name}"
    saved = list(warnings.filters)
    sys.path.append(str(PORT_DIR))
    try:
        import LpAdaption as LA  # noqa: E402
        import LpBallSampling as LBS  # noqa: E402
        import Lowner as LW  # noqa: E402
        import Vol_lp as VL  # noqa: E402
    finally:
        warnings.filters[:] = saved
        sys.path.remove(str(PORT_DIR))
    _PORT.update(LA=LA, LBS=LBS, LW=LW, VL=VL, orig_sample=LBS.LpBall.samplefromball)
    return LA


def _seeded_sampler(gen):
    """Port's LpBall.samplefromball with the RNG source replaced by `gen` (formula copied 1:1 from the port)."""
    def samplefromball(self, number=1):
        psi = gen.standard_gamma(1 / self.pnorm, size=(number, self.dim)) ** (1 / self.pnorm)
        signs = gen.integers(0, 2, size=(number, self.dim)); signs[signs == 0] = -1
        X = psi * signs
        z = gen.random((number, 1)) ** (1 / self.dim)
        y = np.tile(z, (1, self.dim)) * (X / np.tile(np.sum(np.abs(X) ** self.pnorm, axis=1) ** (1 / self.pnorm),
                                                     (1, self.dim)).reshape(self.dim, number).T)
        return y
    return samplefromball


def run_port(oracle, xstart, opts, seed, quiet=True):
    """Run the port's LpAdaption.lpAdaption(). oracle(x: (N,1) array) -> 1/0. Returns (out, n_oracle_calls, stdout)."""
    LA = load_port(); LBS = _PORT["LBS"]
    gen = np.random.default_rng(seed); np.random.seed(seed % 2 ** 32)
    LBS.LpBall.samplefromball = _seeded_sampler(gen)
    calls = [0]

    def orc(x, *a):
        calls[0] += 1; return [int(oracle(np.asarray(x, float).reshape(-1)))]  # port indexes outArgs[0]
    base = {"plotting": False, "bSaving": True, "bSaveCov": False, "savingModulo": 1, "verboseModulo": 10 ** 9,
            "unfeasibleSave": False}
    base.update(opts)
    n = len(np.asarray(xstart).reshape(-1)); r0 = float(base.get("r", 1.0))
    base.setdefault("initQ", np.eye(n).tolist()); base.setdefault("initC", (r0 ** 2 * np.eye(n)).tolist())  # port asserts C == r^2 Q Q
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
            lp = LA.LpAdaption(orc, np.asarray(xstart, float).reshape(-1, 1), base)
            out = lp.lpAdaption()
    finally:
        LBS.LpBall.samplefromball = _PORT["orig_sample"]
    return out, calls[0], buf.getvalue()


# ---------------- reference re-implementation (validation comparator only) ----------------
def lp_ball(gen, n, number, p):
    """Uniform samples in the unit Lp ball (p = inf: uniform in the cube [-1, 1]^n)."""
    if math.isinf(p):
        return gen.uniform(-1, 1, (number, n))
    psi = gen.standard_gamma(1 / p, size=(number, n)) ** (1 / p) * gen.choice([-1.0, 1.0], (number, n))
    nrm = np.sum(np.abs(psi) ** p, axis=1, keepdims=True) ** (1 / p)
    return gen.random((number, 1)) ** (1 / n) * psi / nrm


def vol_lp(n, r, p):
    return (2 * r) ** n if math.isinf(p) else (2 * math.gamma(1 / p + 1) * r) ** n / math.gamma(n / p + 1)


def lp_ref(oracle, xstart, r0, schedule, budget, p=math.inf, seed=0, num_last=0.5, scale=None):
    """Lp-Adaptation core loop (same update rules as the MATLAB original / the port: mean step 1/N_mu, step-size
    ss/sf for target hit probability P, Hansen-2008 adaptive-encoding covariance with ccov1/ccovmu, det(Q)=1).
    schedule: [(P, fraction_of_budget), ...]. Returns dict with the design centre (mean of mu over the last
    `num_last` of the final stage), the volume estimate per stage, final r/Q, sims used and all accepted points.
    oracle(x) -> bool. xstart must be feasible (not re-evaluated, costs 0).
    scale: optional per-coordinate scale (vector) — the proposal is mu + r * diag(scale) Q z."""
    gen = np.random.default_rng(seed); x0 = np.asarray(xstart, float); n = len(x0)
    S = np.ones(n) if scale is None else np.asarray(scale, float)
    mu = x0.copy(); r = float(r0); C = np.eye(n); Q = np.eye(n); invB = np.eye(n); pc = np.zeros(n)
    used = 0; stages = []; acc_pts = []; mu_trace = []
    cp = 1 / math.sqrt(n); l_exp = math.sqrt(n); N_mu = math.e * n
    for si, (P, frac) in enumerate(schedule):
        lam = int(max(4 + math.floor(3 * math.log(n)), math.floor(2 / P)))
        beta = 0.6 / ((n + 1.3) ** 2 + P * lam); ss = 1 + beta * (1 - P); sf = 1 - beta * P
        stage_budget = int(round(frac * budget)) if si < len(schedule) - 1 else budget - used
        s_used = 0; s_acc = 0; s_mus = []; s_rs = []; pc = np.zeros(n)
        while s_used + lam <= stage_budget and used + lam <= budget:
            Z = lp_ball(gen, n, lam, p); X = mu + r * (Z @ Q.T) * S
            ok = np.array([bool(oracle(x)) for x in X]); used += lam; s_used += lam; nf = int(ok.sum()); s_acc += nf
            r *= ss ** nf * sf ** (lam - nf)
            mu_old = mu.copy()
            if nf > 0:
                pop = X[ok]; acc_pts.extend(pop.tolist())
                mu = (1 - 1 / N_mu) * mu + (1 / N_mu) * pop.mean(0)
                dm = (invB @ ((mu - mu_old) / S)); nd = math.sqrt(float(dm @ dm))
                z = (l_exp / nd) * (mu - mu_old) / S if nd > 0 else np.zeros(n)
                pc = (1 - cp) * pc + math.sqrt(cp * (2 - cp)) * z
                Y = (pop - mu_old) / S; arn = np.sqrt(((Y @ invB.T) ** 2).sum(1))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ai = l_exp * np.minimum(1 / np.median(arn), 2 / arn)
                ai[~np.isfinite(ai)] = 1.0
                Zm = (ai[:, None] * Y); cmu = (Zm.T @ Zm) / nf
                ccov1 = 0.6 / ((n + 1.3) ** 2 + nf); ccovmu = min(1 - ccov1, 0.6 * (nf - 1) / nf / ((n + 2) ** 2 + 0.2 * nf))
                C = (1 - ccov1 - ccovmu) * C + ccov1 * np.outer(pc, pc) + ccovmu * cmu
                C = np.triu(C) + np.triu(C, 1).T
                ev, B = np.linalg.eigh(C)
                if np.all(ev > 0) and ev.max() / ev.min() < 1e14:
                    d = np.sqrt(ev); d = d / np.prod(d) ** (1 / n); Q = B @ np.diag(d); invB = np.diag(1 / d) @ B.T
            else:
                pc = (1 - cp) * pc
            s_mus.append(mu.copy()); s_rs.append(r); mu_trace.append(mu.copy())
        k = max(1, int(round(num_last * len(s_mus)))) if s_mus else 0
        centre = np.mean(s_mus[-k:], axis=0) if s_mus else mu.copy()
        r_last = float(np.mean(s_rs[-k:])) if s_rs else r
        p_emp = s_acc / s_used if s_used else float("nan")
        stages.append({"P": P, "lam": lam, "sims": s_used, "p_emp": p_emp, "centre": centre.tolist(), "r_last": r_last,
                       "vol_est": (p_emp * vol_lp(n, r_last, p) * float(np.prod(S))) if s_used else None})
    return {"centre": np.asarray(stages[-1]["centre"]) if stages else mu, "mu_last": mu, "r": r, "Q": Q, "sims": used,
            "stages": stages, "acc_pts": np.array(acc_pts).reshape(-1, n), "mu_trace": np.array(mu_trace).reshape(-1, n)}
