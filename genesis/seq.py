"""Genesis-native small sequence model (self-initialized decoder-only transformer, JAX on CPU).

One implementation serves two research uses:
  - structural creative reasoning: brief characters → plan_v2 program tokens (SeqPlanner)
  - Hybrid Latent Reasoning experiments: forward_embed() accepts continuous input embeddings,
    so soft/latent tokens can be fed without changing the model (genesis.latent).
Lineage: self-initialized; no external weights or tokenizer.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .util import ContractError, sha256_bytes

ARCH = "genesis-seq-transformer/0.1"
SPECIALS = ["<pad>", "<unk>", "<sep>", "<eos>"]


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = SPECIALS + sorted(set(tokens) - set(SPECIALS))
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def enc(self, toks):
        return [self.stoi.get(t, 1) for t in toks]

    def dec(self, ids):
        return [self.itos[i] for i in ids]

    def __len__(self):
        return len(self.itos)


def init_params(key, vocab: int, d: int = 128, layers: int = 3, heads: int = 4, max_len: int = 256) -> dict:
    ks = iter(jax.random.split(key, 4 + 6 * layers))
    n = lambda shape, s: jax.random.normal(next(ks), shape) * s  # noqa: E731
    p = {"emb": n((vocab, d), 0.02), "pos": n((max_len, d), 0.01), "lnf_g": jnp.ones(d), "lnf_b": jnp.zeros(d), "blocks": []}
    for _ in range(layers):
        p["blocks"].append({"ln1_g": jnp.ones(d), "ln1_b": jnp.zeros(d), "qkv": n((d, 3 * d), d ** -0.5),
                            "o": n((d, d), (2 * layers * d) ** -0.5), "ln2_g": jnp.ones(d), "ln2_b": jnp.zeros(d),
                            "w1": n((d, 4 * d), d ** -0.5), "w2": n((4 * d, d), (2 * layers * 4 * d) ** -0.5)})
    return p


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


def forward_embed(p: dict, x: jnp.ndarray, heads: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """x: [B, T, d] input embeddings (token, soft or latent). Returns (logits, final hidden)."""
    B, T, d = x.shape
    h = x + p["pos"][:T]
    mask = jnp.tril(jnp.ones((T, T), bool))
    for blk in p["blocks"]:
        a = _ln(h, blk["ln1_g"], blk["ln1_b"])
        q, k, v = jnp.split(a @ blk["qkv"], 3, -1)
        sh = lambda t: t.reshape(B, T, heads, d // heads).transpose(0, 2, 1, 3)  # noqa: E731
        q, k, v = sh(q), sh(k), sh(v)
        att = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(d // heads), -1e9)
        att = jax.nn.softmax(att, -1)
        h = h + (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d) @ blk["o"]
        m = _ln(h, blk["ln2_g"], blk["ln2_b"])
        h = h + jax.nn.gelu(m @ blk["w1"]) @ blk["w2"]
    hf = _ln(h, p["lnf_g"], p["lnf_b"])
    return hf @ p["emb"].T, hf  # tied output embedding


def forward(p, ids, heads):
    return forward_embed(p, p["emb"][ids], heads)


def masked_ce(logits, targets, mask):
    lp = jax.nn.log_softmax(logits, -1)
    nll = -jnp.take_along_axis(lp, targets[..., None], -1)[..., 0]
    return (nll * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def adam_init(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return {"m": z, "v": jax.tree_util.tree_map(jnp.zeros_like, p), "t": jnp.zeros((), jnp.int32)}


def adam_update(p, g, st, lr, b1=0.9, b2=0.98, eps=1e-8, clip=1.0):
    gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
    g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, clip / (gn + 1e-9)), g)
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, st["m"], g)
    v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, st["v"], g)
    upd = lambda w, mm, vv: w - lr * (mm / (1 - b1 ** t)) / (jnp.sqrt(vv / (1 - b2 ** t)) + eps)  # noqa: E731
    return jax.tree_util.tree_map(upd, p, m, v), {"m": m, "v": v, "t": t}, gn


def save_params(path, params, cfg: dict, vocab: Vocab, meta: dict | None = None) -> str:
    leaves, treedef = jax.tree_util.tree_flatten(params)
    buf = io.BytesIO()
    header = {"cfg": cfg, "vocab": vocab.itos, "meta": meta or {}, "treedef": str(treedef), "n": len(leaves)}
    np.savez(buf, _header=np.frombuffer(json.dumps(header, ensure_ascii=False).encode(), np.uint8),
             **{f"l{i}": np.asarray(x) for i, x in enumerate(leaves)})
    Path(path).write_bytes(buf.getvalue())
    return sha256_bytes(buf.getvalue())


def load_params(path, expect_sha256: str | None = None):
    data = Path(path).read_bytes()
    if expect_sha256 and sha256_bytes(data) != expect_sha256:
        raise ContractError("seq checkpoint hash mismatch")
    z = np.load(io.BytesIO(data))
    header = json.loads(bytes(z["_header"]).decode())
    cfg = header["cfg"]
    skeleton = init_params(jax.random.PRNGKey(0), len(header["vocab"]), cfg["d"], cfg["layers"], cfg["heads"], cfg["max_len"])
    treedef = jax.tree_util.tree_structure(skeleton)
    params = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[f"l{i}"]) for i in range(header["n"])])
    v = Vocab([])
    v.itos = header["vocab"]
    v.stoi = {t: i for i, t in enumerate(v.itos)}
    return params, cfg, v, header["meta"]


def n_params(p) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(p)))


# ------------------------------------------------------------------ brief → program planner
class SeqPlanner:
    """Prompt = brief characters + <sep>; target = program tokens + <eos>."""

    def __init__(self, params, cfg, vocab):
        self.params, self.cfg, self.vocab = params, cfg, vocab
        heads, L = cfg["heads"], cfg["max_len"]
        self._fwd = jax.jit(lambda p, ids: forward(p, ids, heads)[0])
        self.L = L

    @staticmethod
    def example(brief, program_tokens):
        return list(brief) + ["<sep>"], program_tokens

    def generate_batch(self, briefs: list[str], max_new: int = 70, max_brief: int = 96) -> list[list[str]]:
        """Greedy batched decoding (all briefs advance together). Briefs are truncated to max_brief chars."""
        B = len(briefs)
        ids = np.zeros((B, self.L), np.int32)
        pos = np.zeros(B, np.int32)
        for i, b in enumerate(briefs):
            pr = self.vocab.enc(list(b)[:max_brief] + ["<sep>"])
            ids[i, : len(pr)] = pr
            pos[i] = len(pr)
        outs = [[] for _ in range(B)]
        done = np.zeros(B, bool)
        for _ in range(max_new):
            logits = np.asarray(self._fwd(self.params, jnp.asarray(ids)))
            for i in range(B):
                if done[i]:
                    continue
                nxt = int(np.argmax(logits[i, pos[i] - 1]))
                outs[i].append(self.vocab.itos[nxt])
                if self.vocab.itos[nxt] == "<eos>" or pos[i] >= self.L - 1:
                    done[i] = True
                else:
                    ids[i, pos[i]] = nxt
                    pos[i] += 1
            if done.all():
                break
        return outs

    def generate(self, brief: str, max_new: int = 90) -> list[str]:
        prompt = self.vocab.enc(list(brief)[: self.L - max_new - 1] + ["<sep>"])
        ids = np.zeros((1, self.L), np.int32)
        ids[0, : len(prompt)] = prompt
        pos = len(prompt)
        out = []
        for _ in range(max_new):
            logits = np.asarray(self._fwd(self.params, jnp.asarray(ids)))[0, pos - 1]
            nxt = int(np.argmax(logits))
            tok = self.vocab.itos[nxt]
            out.append(tok)
            if tok == "<eos>" or pos >= self.L:
                break
            ids[0, pos] = nxt
            pos += 1
        return out


def train_seq(examples: list[tuple[list[str], list[str]]], *, d=128, layers=3, heads=4, max_len=256, steps=2000,
              batch=32, lr=1e-3, seed=0, log_every=100, vocab: Vocab | None = None):
    vocab = vocab or Vocab([t for a, b in examples for t in a + b])
    cfg = {"arch": ARCH, "d": d, "layers": layers, "heads": heads, "max_len": max_len, "seed": seed}
    X = np.zeros((len(examples), max_len), np.int32)
    Y = np.zeros_like(X)
    M = np.zeros(X.shape, np.float32)
    for i, (a, b) in enumerate(examples):
        seq = vocab.enc(a + b)[:max_len]
        X[i, : len(seq) - 1] = seq[:-1]
        Y[i, : len(seq) - 1] = seq[1:]
        M[i, len(a) - 1: len(seq) - 1] = 1.0  # loss only on program tokens
    params = init_params(jax.random.PRNGKey(seed), len(vocab), d, layers, heads, max_len)
    st = adam_init(params)

    def loss_fn(p, x, y, m):
        return masked_ce(forward(p, x, heads)[0], y, m)

    @jax.jit
    def step(p, st, x, y, m, lr_t):
        loss, g = jax.value_and_grad(loss_fn)(p, x, y, m)
        p, st, gn = adam_update(p, g, st, lr_t)
        return p, st, loss, gn

    rng = np.random.default_rng(seed)
    log, t0 = [], time.perf_counter()
    for s in range(1, steps + 1):
        idx = rng.choice(len(X), batch, replace=len(X) < batch)
        lr_t = lr * min(1.0, s / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        params, st, loss, gn = step(params, st, jnp.asarray(X[idx]), jnp.asarray(Y[idx]), jnp.asarray(M[idx]), lr_t)
        if s % log_every == 0 or s == 1:
            lv = float(loss)
            if not np.isfinite(lv):
                raise ContractError(f"non-finite loss at step {s}")
            log.append({"step": s, "loss": round(lv, 5), "grad_norm": round(float(gn), 4)})
    return params, cfg, vocab, {"log": log, "seconds": round(time.perf_counter() - t0, 1), "n_params": n_params(params)}
