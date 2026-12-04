"""Genesis-native tiny network (self-initialized, no external weights) — numpy only.

Purpose at G0: prove the RENAT-owned training path end to end (init → train → checkpoint →
resume → freeze/adapter → locked eval → release candidate → rollback) on CPU. It is NOT a
claim of creative intelligence; it learns a self-generated oracle mapping intent → IR plan.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from .util import ContractError, sha256_bytes

ARCH = "genesis-tiny-mlp/0.1"
FEAT_DIM = 1024


def featurize(text: str, dim: int = FEAT_DIM) -> np.ndarray:
    """Hashed character 1–3-gram bag (stable across processes: uses sha256, not hash())."""
    s = f" {text.lower()} "
    v = np.zeros(dim, dtype=np.float64)
    for n in (1, 2, 3):
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            idx = int(sha256_bytes(g.encode())[:8], 16) % dim
            v[idx] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm else v


class TinyNet:
    """x → tanh(W1 x + b1) → [class logits | regression]. Adam, deterministic."""

    def __init__(self, n_classes: int, n_reg: int, hidden: int = 64, seed: int = 0, dim: int = FEAT_DIM):
        rng = np.random.default_rng(seed)
        self.cfg = {"arch": ARCH, "n_classes": n_classes, "n_reg": n_reg, "hidden": hidden, "seed": seed, "dim": dim}
        self.p = {
            "W1": rng.normal(0, 1 / np.sqrt(dim), (hidden, dim)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (n_classes + n_reg, hidden)),
            "b2": np.zeros(n_classes + n_reg),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0
        self.frozen: set[str] = set()

    # ------------------------------------------------------------ forward/backward
    def forward(self, X):
        h = np.tanh(X @ self.p["W1"].T + self.p["b1"])
        return h, h @ self.p["W2"].T + self.p["b2"]

    def predict(self, X):
        _, out = self.forward(X)
        C = self.cfg["n_classes"]
        return out[:, :C].argmax(1), out[:, C:]

    def loss_grad(self, X, y_cls, y_reg, reg_w: float = 1.0):
        C = self.cfg["n_classes"]
        h, out = self.forward(X)
        logits = out[:, :C]
        z = logits - logits.max(1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        n = len(X)
        ce = -np.log(prob[np.arange(n), y_cls] + 1e-12).mean()
        diff = out[:, C:] - y_reg
        mse = (diff ** 2).mean()
        d_out = np.zeros_like(out)
        d_out[:, :C] = prob
        d_out[np.arange(n), y_cls] -= 1
        d_out[:, :C] /= n
        d_out[:, C:] = reg_w * 2 * diff / diff.size
        g = {"W2": d_out.T @ h, "b2": d_out.sum(0)}
        dh = (d_out @ self.p["W2"]) * (1 - h ** 2)
        g["W1"] = dh.T @ X
        g["b1"] = dh.sum(0)
        return ce + reg_w * mse, {"ce": ce, "mse": mse}, g

    def adam_step(self, g, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.step += 1
        for k in self.p:
            if k in self.frozen:
                continue
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.step)
            vh = self.v[k] / (1 - b2 ** self.step)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    # ------------------------------------------------------------ checkpoint
    def save(self, path: str | Path, meta: dict | None = None) -> str:
        buf = io.BytesIO()
        arrays = {f"p_{k}": v for k, v in self.p.items()}
        arrays.update({f"m_{k}": v for k, v in self.m.items()})
        arrays.update({f"v_{k}": v for k, v in self.v.items()})
        header = {"cfg": self.cfg, "step": self.step, "frozen": sorted(self.frozen), "meta": meta or {}}
        arrays["_header"] = np.frombuffer(json.dumps(header, sort_keys=True).encode(), dtype=np.uint8)
        np.savez(buf, **arrays)
        data = buf.getvalue()
        Path(path).write_bytes(data)
        return sha256_bytes(data)

    @classmethod
    def load(cls, path: str | Path, expect_sha256: str | None = None) -> "TinyNet":
        data = Path(path).read_bytes()
        if expect_sha256 and sha256_bytes(data) != expect_sha256:
            raise ContractError(f"checkpoint hash mismatch for {path}")
        z = np.load(io.BytesIO(data))
        header = json.loads(bytes(z["_header"]).decode())
        cfg = header["cfg"]
        if cfg["arch"] != ARCH:
            raise ContractError(f"incompatible arch {cfg['arch']}")
        net = cls(cfg["n_classes"], cfg["n_reg"], cfg["hidden"], cfg["seed"], cfg["dim"])
        for k in net.p:
            net.p[k], net.m[k], net.v[k] = z[f"p_{k}"].copy(), z[f"m_{k}"].copy(), z[f"v_{k}"].copy()
        net.step, net.frozen = header["step"], set(header["frozen"])
        net.meta = header["meta"]
        return net

    def param_hash(self) -> str:
        return sha256_bytes(b"".join(self.p[k].tobytes() for k in sorted(self.p)))
