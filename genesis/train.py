"""The single Genesis training path (G0: numpy TinyNet on CPU).

Contract: data comes only from an Experience training manifest; each run records data/code
hashes, seed and checkpoints; smoke checks verify finite loss/gradients, changed trainable
tensors, unchanged frozen tensors, and bitwise save→resume equivalence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import PLAN_LAWS
from .nn import TinyNet, featurize
from .util import ContractError, sha256_obj


def arrays(cases: list[dict]):
    X = np.stack([featurize(c["intent"]) for c in cases])
    y = np.array([PLAN_LAWS.index(c["target"]["law_kind"]) for c in cases])
    r = np.array([[c["target"]["smoothing_s"]] for c in cases])
    return X, y, r


def train(net: TinyNet, X, y, r, steps: int, *, batch: int = 64, lr: float = 3e-3, seed: int = 0,
          log_every: int = 10, on_step=None) -> list[dict]:
    """Deterministic minibatch Adam. Batch order depends only on (seed, global step)."""
    log = []
    for _ in range(steps):
        rng = np.random.default_rng([seed, net.step])
        idx = rng.choice(len(X), size=min(batch, len(X)), replace=False)
        loss, parts, g = net.loss_grad(X[idx], y[idx], r[idx])
        if not np.isfinite(loss) or not all(np.all(np.isfinite(v)) for v in g.values()):
            raise ContractError(f"non-finite loss/gradient at step {net.step}")
        net.adam_step(g, lr=lr)
        if net.step % log_every == 0 or net.step == 1:
            log.append({"step": net.step, "loss": float(loss), **{k: float(v) for k, v in parts.items()}})
        if on_step:
            on_step(net)
    return log


def smoke(cases: list[dict], work_dir: str | Path, seed: int = 0, steps: int = 20) -> dict:
    """20-step smoke (04-weight-training.md): finite, changed/frozen, save/resume/load equivalence."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    X, y, r = arrays(cases)
    out = {}

    # full training: all tensors change
    net = TinyNet(len(PLAN_LAWS), 1, seed=seed)
    before = {k: v.copy() for k, v in net.p.items()}
    train(net, X, y, r, steps, seed=seed)
    out["all_tensors_changed"] = all(not np.array_equal(before[k], net.p[k]) for k in net.p)

    # adapter-style: freeze W1/b1, only head trains
    ad = TinyNet(len(PLAN_LAWS), 1, seed=seed)
    ad.frozen = {"W1", "b1"}
    b2 = {k: v.copy() for k, v in ad.p.items()}
    train(ad, X, y, r, steps, seed=seed)
    out["frozen_unchanged"] = all(np.array_equal(b2[k], ad.p[k]) for k in ("W1", "b1"))
    out["head_changed"] = all(not np.array_equal(b2[k], ad.p[k]) for k in ("W2", "b2"))

    # resume equivalence: 2N straight vs N → save → load (fresh object) → N
    a = TinyNet(len(PLAN_LAWS), 1, seed=seed)
    train(a, X, y, r, 2 * steps, seed=seed)
    b = TinyNet(len(PLAN_LAWS), 1, seed=seed)
    train(b, X, y, r, steps, seed=seed)
    h = b.save(work_dir / "smoke_mid.npz")
    c = TinyNet.load(work_dir / "smoke_mid.npz", expect_sha256=h)
    train(c, X, y, r, steps, seed=seed)
    out["resume_bitwise_equal"] = a.param_hash() == c.param_hash()
    try:
        (work_dir / "smoke_mid.npz").write_bytes((work_dir / "smoke_mid.npz").read_bytes()[:-7] + b"corrupt")
        TinyNet.load(work_dir / "smoke_mid.npz", expect_sha256=h)
        out["corruption_detected"] = False
    except (ContractError, Exception):
        out["corruption_detected"] = True
    out["pass"] = all(v for k, v in out.items())
    return out


def data_hash(cases: list[dict]) -> str:
    return sha256_obj([[c["intent"], c["target"]] for c in cases])
