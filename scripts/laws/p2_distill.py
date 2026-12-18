"""P2 stage-1 distiller (runs ONLY in the isolated venv /home/claude/venvs/p2, which has PySINDy 2.1.0, MIT).

stdin : {"Theta": [[...]] (n_samples x n_terms), "Y": [[...]] (n_samples x n_targets), "names": [...],
         "threshold": float, "alpha": float, "n_models": int, "seed": int}
stdout: {"coef": [[...]] (n_targets x n_terms, STLSQ on all samples), "incl_prob": [[...]] (E-SINDy bagging inclusion
         probability per term), "r2": [...], "pysindy": version, "cpu_s": float}
Called by scripts/laws/p2_stage1.py through a subprocess so the search process (system python: cma, torch) and the
distiller environment stay separate. STLSQ = Brunton et al. 2016; bagging = E-SINDy (Fasel et al. 2022).
"""
import json
import sys
import time

import numpy as np
import pysindy as ps


def main():
    t0 = time.process_time()
    req = json.load(sys.stdin)
    Th = np.asarray(req["Theta"], float); Y = np.asarray(req["Y"], float)
    sd = Th.std(0); sd[sd < 1e-12] = 1.0  # column scaling so one threshold fits all terms; undone below
    Z = Th / sd
    np.random.seed(int(req.get("seed", 0)))
    opt = ps.STLSQ(threshold=float(req["threshold"]), alpha=float(req.get("alpha", 1e-3)), max_iter=50)
    opt.fit(Z, Y)
    coef = np.asarray(opt.coef_) / sd[None, :]
    ens = ps.EnsembleOptimizer(opt=ps.STLSQ(threshold=float(req["threshold"]), alpha=float(req.get("alpha", 1e-3)), max_iter=50),
                               bagging=True, n_models=int(req.get("n_models", 20)))
    ens.fit(Z, Y)
    incl = (np.abs(np.asarray(ens.coef_list)) > 0).mean(0)
    pred = Th @ coef.T
    r2 = [float(1 - np.var(Y[:, j] - pred[:, j]) / (np.var(Y[:, j]) + 1e-12)) for j in range(Y.shape[1])]
    json.dump({"coef": coef.tolist(), "incl_prob": incl.tolist(), "r2": r2, "pysindy": ps.__version__,
               "cpu_s": round(time.process_time() - t0, 3)}, sys.stdout)


if __name__ == "__main__":
    main()
