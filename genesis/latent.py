"""Hybrid Latent Reasoning — small controlled experiment (LATENT_REASONING.md, step 2 at toy scale).

Task: k-hop modular arithmetic chains, e.g.  a=3;b=a+4;c=b*2;?c>b7c4=4
  prompt "a=3;b=a+4;c=b*2;?c>"   CoT "b7c4"   then "=" answer.
One self-initialized transformer (genesis.seq) is trained on explicit CoT; then, with weights FROZEN:
  cot_discrete   greedy language CoT (baseline, the path that must be preserved)
  no_cot         answer immediately after ">" (same model)  · direct  separate model trained without CoT
  soft           Soft Thinking: feed probability-weighted embedding mixtures for thinking steps
  soft_gumbel    Stochastic Soft Thinking (Gumbel-softmax, τ) single sample and 5-sample vote
  lrt            LRT-style: frozen base + small trained module mapping the prompt state to K latent
                 vectors inserted after ">" then "=" → answer (base parameters verified unchanged)
  lrt_zero / lrt_random / pause   ablations: latent vectors zeroed / random with matched norm /
                 K learned prompt-independent vectors (extra positions, no conditional computation)
Reported: accuracy per hop count (in-distribution 2–4, longer 5–6), forward passes, wall time.
Toy-scale evidence only; it does not transfer to Nemotron/Qwen without G1 replication.
"""
from __future__ import annotations

import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import seq
from .util import sha256_bytes

VARS = "abcdefgh"
OPS = "+*-"


def problem(rng, hops):
    v = int(rng.integers(0, 10))
    prompt, cot, vals = f"a={v};", "", [v]
    for i in range(1, hops + 1):
        op, c = OPS[int(rng.integers(0, 3))], int(rng.integers(1, 10))
        prev = vals[-1]
        v = (prev + c) % 10 if op == "+" else (prev * c) % 10 if op == "*" else (prev - c) % 10
        vals.append(v)
        prompt += f"{VARS[i]}={VARS[i-1]}{op}{c};"
        cot += f"{VARS[i]}{v}"
    prompt += f"?{VARS[hops]}>"
    return prompt, cot, str(v)


def dataset(n, hops_choices, seed, with_cot=True):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        h = int(rng.choice(hops_choices))
        p, c, a = problem(rng, h)
        out.append((list(p), (list(c) if with_cot else []) + ["=", a, "<eos>"], h, a))
    return out


VOCAB = seq.Vocab(list("0123456789" + VARS + "=;+*-?>"))
CFG = {"d": 96, "layers": 3, "heads": 4, "max_len": 64}


def train_base(with_cot: bool, steps: int, seed: int = 0):
    data = dataset(6000, [2, 3, 4], seed=seed + (0 if with_cot else 1), with_cot=with_cot)
    ex = [(a, b) for a, b, _, _ in data]
    return seq.train_seq(ex, steps=steps, seed=seed, vocab=VOCAB, log_every=250, lr=2e-3, **CFG)


def _emb(p, toks):
    return p["emb"][jnp.asarray(VOCAB.enc(toks))]


def _groups(test):
    g = {}
    for a, b, h, ans in test:
        g.setdefault(h, []).append((a, ans))
    return g


def _make_fwd(heads):
    return jax.jit(lambda p, x: seq.forward_embed(p, x, heads))


def eval_decode(p, test, mode, *, tau=0.5, samples=1, seed=0, max_think=None):
    """mode: discrete | soft | gumbel | none. Returns acc per hops and forward-pass count."""
    fwd = _make_fwd(CFG["heads"])
    eq_id = VOCAB.stoi["="]
    E = p["emb"]
    res, passes = {}, 0
    key = jax.random.PRNGKey(seed)
    for h, items in sorted(_groups(test).items()):
        prompts = jnp.stack([_emb(p, a) for a, _ in items])       # [B, P, d]
        answers = np.array([VOCAB.stoi[ans] for _, ans in items])
        votes = np.zeros((len(items), 10))
        for s in range(samples):
            x = prompts
            limit = max_think if max_think is not None else 2 * h + 2
            if mode != "none":
                for _ in range(limit):
                    logits, _ = fwd(p, x)
                    passes += 1
                    lg = logits[:, -1]
                    if mode == "discrete":
                        nxt = E[jnp.argmax(lg, -1)]
                    else:
                        if mode == "gumbel":
                            key, sk = jax.random.split(key)
                            lg = lg + jax.random.gumbel(sk, lg.shape)
                            pr = jax.nn.softmax(lg / tau, -1)
                        else:
                            pr = jax.nn.softmax(lg, -1)
                        nxt = pr @ E                                   # concept token
                    x = jnp.concatenate([x, nxt[:, None]], 1)
                    # stop thinking for the whole group once every row's argmax says "=" (end of thought)
                    if bool(jnp.all(jnp.argmax(lg, -1) == eq_id)):
                        break
            # force the answer: append "=" then read the next-token argmax restricted to digits
            x = jnp.concatenate([x, jnp.broadcast_to(E[eq_id], (x.shape[0], 1, E.shape[1]))], 1)
            logits, _ = fwd(p, x)
            passes += 1
            digit_logits = np.asarray(logits[:, -1, :])[:, [VOCAB.stoi[str(i)] for i in range(10)]]
            votes[np.arange(len(items)), digit_logits.argmax(1)] += 1
        pred = np.array([VOCAB.stoi[str(i)] for i in votes.argmax(1)])
        res[h] = float((pred == answers).mean())
    return {"acc_by_hops": res, "forward_passes": passes}


# ------------------------------------------------------------------ LRT-style latent module
def init_lrt(key, d, K, hidden=192):
    k1, k2 = jax.random.split(key)
    return {"w1": jax.random.normal(k1, (d, hidden)) * d ** -0.5, "b1": jnp.zeros(hidden),
            "w2": jax.random.normal(k2, (hidden, K * d)) * hidden ** -0.5 * 0.1, "b2": jnp.zeros(K * d)}


def lrt_latents(m, hstate, K, d, scale):
    z = jax.nn.gelu(hstate @ m["w1"] + m["b1"]) @ m["w2"] + m["b2"]
    z = z.reshape(-1, K, d)
    return scale * z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-6)  # embedding-norm-matched


def train_lrt(base, K, steps, *, conditional=True, seed=0):
    d = CFG["d"]
    scale = float(jnp.linalg.norm(base["emb"], axis=-1).mean())
    data = dataset(6000, [2, 3, 4], seed=seed + 7, with_cot=False)
    by_h = {}
    for a, b, h, ans in data:
        by_h.setdefault(h, []).append((a, ans))
    key = jax.random.PRNGKey(seed)
    m = init_lrt(key, d, K) if conditional else {"pause": jax.random.normal(key, (K, d)) * 0.02}
    st = seq.adam_init(m)
    eq = base["emb"][VOCAB.stoi["="]]
    digits = jnp.asarray([VOCAB.stoi[str(i)] for i in range(10)])
    heads = CFG["heads"]

    def loss_fn(m, prompts, ans):
        _, hs = seq.forward_embed(base, prompts, heads)
        if conditional:
            lat = lrt_latents(m, hs[:, -1], K, d, scale)
        else:
            lat = jnp.broadcast_to(scale * m["pause"] / (jnp.linalg.norm(m["pause"], axis=-1, keepdims=True) + 1e-6),
                                   (prompts.shape[0], K, d))
        x = jnp.concatenate([prompts, lat, jnp.broadcast_to(eq, (prompts.shape[0], 1, d))], 1)
        logits, _ = seq.forward_embed(base, x, heads)
        lg = logits[:, -1][:, digits]
        return -jnp.mean(jax.nn.log_softmax(lg)[jnp.arange(len(ans)), ans])

    @jax.jit
    def step(m, st, prompts, ans):
        l, g = jax.value_and_grad(loss_fn)(m, prompts, ans)
        m, st, _ = seq.adam_update(m, g, st, 2e-3)
        return m, st, l

    rng = np.random.default_rng(seed)
    hs = sorted(by_h)
    log = []
    for s in range(1, steps + 1):
        h = hs[s % len(hs)]
        pool = by_h[h]
        idx = rng.choice(len(pool), 64, replace=False)
        prompts = jnp.stack([base["emb"][jnp.asarray(VOCAB.enc(pool[i][0]))] for i in idx])
        ans = jnp.asarray([int(pool[i][1]) for i in idx])
        m, st, l = step(m, st, prompts, ans)
        if s % 200 == 0:
            log.append({"step": s, "loss": round(float(l), 4)})
    return m, scale, log


def eval_lrt(base, m, test, K, scale, variant="lrt", seed=0):
    d, heads = CFG["d"], CFG["heads"]
    fwd = _make_fwd(heads)
    eq = base["emb"][VOCAB.stoi["="]]
    digits = [VOCAB.stoi[str(i)] for i in range(10)]
    rng = np.random.default_rng(seed)
    res, passes = {}, 0
    for h, items in sorted(_groups(test).items()):
        prompts = jnp.stack([_emb(base, a) for a, _ in items])
        _, hs = fwd(base, prompts)
        passes += 1
        if variant == "pause":
            lat = jnp.broadcast_to(scale * m["pause"] / (jnp.linalg.norm(m["pause"], axis=-1, keepdims=True) + 1e-6),
                                   (len(items), K, d))
        else:
            lat = lrt_latents(m, hs[:, -1], K, d, scale)
            if variant == "lrt_zero":
                lat = jnp.zeros_like(lat)
            elif variant == "lrt_random":
                r = jnp.asarray(rng.standard_normal(lat.shape))
                lat = scale * r / jnp.linalg.norm(r, axis=-1, keepdims=True)
        x = jnp.concatenate([prompts, lat, jnp.broadcast_to(eq, (len(items), 1, d))], 1)
        logits, _ = fwd(base, x)
        passes += 1
        pred = np.asarray(logits[:, -1])[:, digits].argmax(1)
        res[h] = float((pred == np.array([int(a) for _, a in items])).mean())
    return {"acc_by_hops": res, "forward_passes": passes}


def params_hash(p):
    return sha256_bytes(b"".join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))


def run(steps_base=2500, steps_lrt=1200, K=4, seed=0) -> dict:
    t0 = time.perf_counter()
    rep = {"task": "k-hop modular arithmetic chains", "cfg": CFG, "K": K}
    base, cfg, _, info = train_base(True, steps_base, seed)
    direct, _, _, info_d = train_base(False, steps_base, seed)
    rep["train"] = {"cot_base": {"seconds": info["seconds"], "last": info["log"][-1], "n_params": info["n_params"]},
                    "direct": {"seconds": info_d["seconds"], "last": info_d["log"][-1]}}
    h0 = params_hash(base)
    test = dataset(1200, [2, 3, 4, 5, 6], seed=1234, with_cot=True)
    R = {}
    for name, kw in {"cot_discrete": dict(mode="discrete"), "no_cot": dict(mode="none"), "soft": dict(mode="soft"),
                     "soft_gumbel_t0.5": dict(mode="gumbel", tau=0.5),
                     "soft_gumbel_t0.5_vote5": dict(mode="gumbel", tau=0.5, samples=5)}.items():
        t = time.perf_counter()
        R[name] = eval_decode(base, test, **kw)
        R[name]["seconds"] = round(time.perf_counter() - t, 2)
    R["direct_model"] = eval_decode(direct, test, mode="none")
    m, scale, lrt_log = train_lrt(base, K, steps_lrt, conditional=True, seed=seed)
    pause, _, pause_log = train_lrt(base, K, steps_lrt, conditional=False, seed=seed)
    for v in ("lrt", "lrt_zero", "lrt_random"):
        R[v] = eval_lrt(base, m, test, K, scale, v)
    R["pause"] = eval_lrt(base, pause, test, K, scale, "pause")
    rep["base_unchanged_after_lrt"] = params_hash(base) == h0
    rep["lrt_train_log"] = lrt_log[-2:]
    rep["pause_train_log"] = pause_log[-2:]
    for r in R.values():
        a = r["acc_by_hops"]
        r["in_dist_2_4"] = round(float(np.mean([a[h] for h in (2, 3, 4)])), 4)
        r["longer_5_6"] = round(float(np.mean([a[h] for h in (5, 6)])), 4)
    rep["results"] = R
    rep["n_test"] = len(test)
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    return rep


if __name__ == "__main__":
    import sys
    print(json.dumps(run(*(int(x) for x in sys.argv[1:3])) if len(sys.argv) > 2 else run(), indent=1))
