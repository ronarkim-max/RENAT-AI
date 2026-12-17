"""Synthetic sensitivity check for the assumptions in E1 power(), never opens any target sets."""
import json
import numpy as np
from scipy.optimize import brentq

# Public aggregate inputs only, FINAL-CONFIG.json (2026-12-17).
ALPHA, BETA, SIGMA, HET, N = .132, .434, .0945, .2746, 114


def panel(seed, count, shift, shared=False):
    rng = np.random.default_rng(seed)
    a = rng.beta(ALPHA, BETA, (count, N, 1))
    shock = rng.normal(0, HET, a.shape)
    shape = (count, 1 if shared else N, 3)
    def perturb(x):
        return np.clip(x + rng.normal(0, SIGMA, shape), 0, 1)
    return perturb(a), perturb(np.clip(a + np.clip(shift + shock, -1, 1), 0, 1))


def calibrate(target, shared=False):
    def error(x):
        a, b = panel(1217, 1000, x, shared)
        return float((b-a).mean())-target
    return brentq(error, -.6, .6)


def check(shift, shared=False, count=2000, permutations=2000):
    # Separate calibration and evaluation streams. Keep the original comparison
    # with a second centred normal null for this diagnostic only.
    a, b = panel(1218, count, shift, shared)
    rng = np.random.default_rng(1219)
    d = ((rng.binomial(5, b)-rng.binomial(5, a))/5).mean(2)
    null = rng.normal(0, HET, d.shape)
    def pvalue(x):
        # Shared random signs across replications within a block reduce
        # memory/time. Two contrasts use independent streams. No official p values.
        out = []
        for i in range(0, len(x), 40):
            signs = rng.choice([-1., 1.], (permutations, N))
            z = x[i:i+40]
            out.extend(((z @ signs.T) >= z.sum(1)[:, None]-1e-10).mean(1))
        return np.array(out)
    p, q = pvalue(d), pvalue(null)
    adj = np.where(p <= q, 2*p, np.maximum(p, 2*q))
    return dict(shared_seed_effect=shared, latent_shift=float(shift), mean_A=float(a.mean()),
                mean_B=float(b.mean()), effective_delta_pp=float(100*(b-a).mean()),
                observed_delta_pp=float(100*d.mean()), rejection_fraction=float((adj < .05).mean()),
                replications=count, permutations=permutations)


def run():
    return {name: check(shift, shared) for name, shift, shared in [
        ("nominal_10", .10, False), ("nominal_zero", 0., False),
        ("calibrated_10", calibrate(.10), False), ("calibrated_zero", calibrate(0.), False),
        ("shared_10", calibrate(.10, True), True), ("shared_zero", calibrate(0., True), True)]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
