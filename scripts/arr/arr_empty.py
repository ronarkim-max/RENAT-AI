# UNREVIEWED / INCOMPLETE: subagent stopped mid-task 12-18 16:26 by user stop. Not validated; do not use results without review.
"""ARR-EMPTY (research/genesis/arr-2026-12-18/RESULTS-ARR-EMPTY.md; EXPLORATORY).

Why do ARR-6S / ARR-4R leave the generated roles (body, motion, drums) empty in the ART-1 harness?
Diagnoses on the ARR-1 test split (dev only; no sealed set, no ART-1 key or manifest is read) and tries inference-side
("harness") fixes, reported separately from the network's own numbers.

  python arr_empty.py check  <S_ckpt,json> <B_ckpt,json>            # batched sampler == art1_prep.sample_conditional story
  python arr_empty.py calib  <ckpt,json> [n=]                       # teacher-forced P(free role inactive) vs truth
  python arr_empty.py sample <ckpt,json> <out.json> cfg=<name> [seeds=5] [K=1]   # conditional sampling, one config
  python arr_empty.py orig   <out.json>                                # same metrics on the original plans (O)

All sampling is conditional on the song's own ground/air plan (as ART-1), plan length 32, excerpt bars 8..17.
CPU, 1 thread, nice 19."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "art1"))
import art1_prep as A  # noqa: E402

torch.set_num_threads(1)
ROOT = HERE.parents[1]
R, LAGS, FIXED, FREE = A.R, A.LAGS, A.FIXED, A.FREE
L_PLAN, EX0, EXN = A.L_PLAN, A.EX0, A.EXN

# harness configs (inference only; the network is unchanged)
CFGS = {
    "base":      dict(bar0="zero"),                        # ART-1 harness exactly
    "bar0train": dict(bar0="train"),                        # bar 0 free roles from a random train song's bar 0 (T3 sampler)
    "bar0oracle": dict(bar0="oracle"),                      # diagnostic only: the song's own bar-0 free tokens (leaks O)
    "bar0model": dict(bar0="model"),                        # bar 0 free roles sampled from the model's own t=1 prediction
    "bias1":     dict(bar0="zero", zbias=1.0),              # logit -1 on the inactive token of free roles
    "bias2":     dict(bar0="zero", zbias=2.0),
    "temp1.3":   dict(bar0="zero", temp=1.3),               # generator temperature on free roles
    "nocopy0":   dict(bar0="zero", nocopy0=True),           # forbid the joint repeat of a bar whose free roles are all empty
    "reject":    dict(bar0="zero", reject=True),            # resample until the excerpt has >= 1 free note (K tries)
    "train+bias1": dict(bar0="train", zbias=1.0),
    "train+reject": dict(bar0="train", reject=True),
    "posreal":   dict(bar0="zero", posreal=True),           # position features with the song's real length, not 32
    "train+posreal": dict(bar0="train", posreal=True),
    "head":      dict(bar0="head"),                         # NETWORK-side: learned bar-0 head p(free bar 0 | fixed bar 0)
}


def load(spec):
    ck, js = spec.split(","); return A.load_net(ck, js)


def data(min_len=L_PLAN):
    D = np.load(ROOT / "var/arr/arr1.npz"); F, M, lens, split, names = D["F"], D["M"], D["lens"], D["split"], D["names"]
    C = np.load(ROOT / "var/arr/run1/rhythm_centers.npy"); st = np.concatenate([[0], np.cumsum(lens)[:-1]])

    def toks(i, n):
        f, m = F[st[i]:st[i] + n], M[st[i]:st[i] + n]
        bits = ((m[..., None] >> np.arange(16)) & 1).astype(np.float32); rc = ((bits[..., None, :] - C[None, None]) ** 2).sum(-1).argmin(-1)
        return np.where(f[..., 0] > 0, 1 + (((f[..., 1] * 3 + f[..., 2]) * 7 + f[..., 3]) * 32 + rc), 0).astype(np.int64)
    test = []
    for i in np.where(split == "test")[0]:
        if lens[i] < min_len:
            continue
        ex = F[st[i]:st[i] + L_PLAN][EX0:EX0 + EXN]
        rule = bool((ex[:, 0, 0] > 0).mean() >= 0.8 and (ex[:, 3, 0] > 0).mean() >= 0.8)   # the ART-1 candidate rule
        test.append({"i": int(i), "name": str(names[i]), "len": int(lens[i]), "tok": toks(i, L_PLAN), "art1_rule": rule})
    tr = np.where(split == "train")[0]; rng = np.random.default_rng(0)
    bar0 = np.stack([toks(i, 1)[0] for i in rng.choice(tr, 4000, replace=False)])          # train bar-0 tokens (all roles)
    return test, bar0, toks, (F, M, lens, split, st)


def sample_batch(net, fixed, gen, bar0="zero", zbias=0.0, temp=1.0, nocopy0=False, bar0_pool=None, oracle0=None, lens=None):
    """Batched version of art1_prep.sample_conditional (same generative story) plus harness options.
    fixed [N,L,R] (fixed roles used), returns plans [N,L,R] and joint-choice counts."""
    N, L, _ = fixed.shape; xs = torch.zeros((N, L, R), dtype=torch.long); fp = torch.tensor(fixed)
    for r in FIXED:
        xs[:, :, r] = fp[:, :, r]
    if bar0 == "train":
        pick = torch.randint(len(bar0_pool), (N,), generator=gen); b0 = torch.tensor(bar0_pool)[pick]
        for r in FREE:
            xs[:, 0, r] = b0[:, r]
    elif bar0 == "head":
        hd = HEAD["m"]; h0 = bar0_feats(HEAD["net"], torch.tensor(fixed[:, 0]))
        with torch.no_grad():
            lgh = hd(h0)                                                     # [N,3,V]
        for q, r in enumerate(FREE):
            xs[:, 0, r] = torch.multinomial(lgh[:, q].softmax(-1), 1, generator=gen)[:, 0]
    elif bar0 == "oracle":
        for r in FREE:
            xs[:, 0, r] = torch.tensor(oracle0[:, r])
    if lens is None:
        pp = torch.tensor(A.pos_feats(L)[None]).expand(N, -1, -1)
    else:
        pp = torch.tensor(np.stack([A.pos_feats(int(n))[:L] for n in lens]))
    zc = np.zeros(1 + len(LAGS), int); ar = torch.arange(N)
    with torch.no_grad():
        t_start = 1
        if bar0 == "model":
            # the model never predicts bar 0; use its t=1 prediction from (fixed bar 0, free empty) as the bar-0 draw
            h, lg, _ = net.core(xs[:, :1], pp[:, 1:2]); gates = net.gate(h[:, -1]).view(N, R, len(LAGS) + 1).softmax(-1)
            pr = lg[:, -1].softmax(-1)
            for r in FREE:
                p = pr[:, r].clone(); p[:, 0] = 0; xs[:, 0, r] = torch.multinomial(p + 1e-12, 1, generator=gen)[:, 0]
        for t in range(t_start, L):
            h, lg, lpi = net.core(xs[:, :t], pp[:, 1:t + 1])
            gates = net.gate(h[:, -1]).view(N, R, len(LAGS) + 1).softmax(-1)
            mix = gates[..., :1] * lg[:, -1].softmax(-1)
            mixf = gates[..., :1] * (lg[:, -1] / temp).softmax(-1) if temp != 1.0 else mix.clone()
            for j, Lg in enumerate(LAGS):
                if t >= Lg:
                    mix = mix.scatter_add(-1, xs[:, t - Lg][..., None], gates[..., j + 1:j + 2])
                    mixf = mixf.scatter_add(-1, xs[:, t - Lg][..., None], gates[..., j + 1:j + 2])
            lmix = (mix + 1e-6).log()
            lw = lpi[:, -1].clone(); lw[:, 0] = lw[:, 0] + sum(lmix[ar, r, fp[:, t, r]] for r in FIXED)
            for j, Lg in enumerate(LAGS):
                if t < Lg:
                    lw[:, j + 1] = -1e9; continue
                ok = torch.ones(N, dtype=torch.bool)
                for r in FIXED:
                    ok &= xs[:, t - Lg, r] == fp[:, t, r]
                if nocopy0:
                    ok &= (xs[:, t - Lg][:, list(FREE)] > 0).any(-1)
                lw[:, j + 1] = torch.where(ok, lw[:, j + 1], torch.full_like(lw[:, j + 1], -1e9))
            z = torch.multinomial(lw.softmax(-1), 1, generator=gen)[:, 0]; zc += np.bincount(z.numpy(), minlength=1 + len(LAGS))
            pf = mixf + 1e-6
            if zbias:
                pf[:, :, 0] = pf[:, :, 0] * np.exp(-zbias)
            for r in FREE:
                g = torch.multinomial(pf[:, r], 1, generator=gen)[:, 0]
                src = torch.stack([xs[:, max(t - Lg, 0), r] for Lg in LAGS], 1)[ar, (z - 1).clamp_min(0)]
                xs[:, t, r] = torch.where(z > 0, src, g)
    return xs.numpy(), zc


HEAD = {}


def bar0_feats(net, b0):
    """frozen-network state after reading a bar-0 frame whose free roles are masked to 0 -> [N,H]."""
    x = torch.zeros((len(b0), 1, R), dtype=torch.long)
    for r in FIXED:
        x[:, 0, r] = b0[:, r]
    p = torch.tensor(A.pos_feats(L_PLAN)[None, :1]).expand(len(b0), -1, -1)
    with torch.no_grad():
        h, _, _ = net.core(x, p)
    return h[:, 0]


class Bar0Head(torch.nn.Module):
    """small learned prior over the free roles' bar-0 tokens given the frozen network's reading of the fixed roles;
    output tied to the frozen token embedding (only proj + bias are trained: H*3E + 3V params)."""
    def __init__(s, net):
        super().__init__(); s.emb = net.emb.weight.detach(); H = net.proj.in_features; E = s.emb.shape[1]
        s.proj = torch.nn.Linear(H, 3 * E); s.bias = torch.nn.Parameter(torch.zeros(3, s.emb.shape[0])); s.E = E

    def forward(s, h):
        return s.proj(h).view(len(h), 3, s.E) @ s.emb.T + s.bias


def cmd_head(spec, out, epochs=60):
    """NETWORK-side CPU exploration: train Bar0Head on ARR-1 train songs' bar 0 (dev data only), report test bar-0 bits
    against the unconditional marginal and the ART-1 harness's implicit 'all free empty'."""
    net, info = load(spec); D = np.load(ROOT / "var/arr/arr1.npz"); lens, split = D["lens"], D["split"]
    _, _, toks, _ = data(min_len=2); tg = {}
    for sp in ("train", "val", "test"):
        idx = [i for i in np.where(split == sp)[0] if lens[i] >= 2]; b0 = torch.tensor(np.stack([toks(i, 1)[0] for i in idx]))
        tg[sp] = (bar0_feats(net, b0), b0[:, list(FREE)])
    torch.manual_seed(0); hd = Bar0Head(net); opt = torch.optim.Adam(hd.parameters(), 3e-3, weight_decay=1e-4); best = (1e9, None); curve = []

    def bits(sp):
        with torch.no_grad():
            lp = hd(tg[sp][0]).log_softmax(-1).gather(-1, tg[sp][1][..., None])[..., 0]
        return float(-lp.mean() / np.log(2))
    X, Y = tg["train"]
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            j = perm[i:i + 256]; loss = -hd(X[j]).log_softmax(-1).gather(-1, Y[j][..., None]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = bits("val"); curve.append(round(v, 4))
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in hd.state_dict().items()}, ep)
    hd.load_state_dict(best[1])
    V = hd.emb.shape[0]; cnt = np.ones((3, V)) * 0.01
    for q in range(3):
        np.add.at(cnt[q], Y[:, q].numpy(), 1)
    marg = np.log2(cnt / cnt.sum(1, keepdims=True)); yt = tg["test"][1].numpy()
    res = {"model": info, "params_head": int(sum(p.numel() for p in hd.parameters())), "val_curve": curve, "best_epoch": best[2],
           "test_bar0_bits_per_role": {"head": round(bits("test"), 4), "train_marginal": round(float(-np.mean([marg[q, yt[:, q]] for q in range(3)])), 4)},
           "test_bar0_free_all_empty_true": round(float((yt == 0).all(1).mean()), 4),
           "n": {k: len(v[1]) for k, v in tg.items()}}
    torch.save(hd.state_dict(), out); json.dump(res, open(str(out) + ".json", "w"), indent=1); print(json.dumps(res))


def n_notes_tok(tok, r):
    """number of notes the ART-1 realizer makes for one active token (pitched: steps x pitches; drums: steps)."""
    dens, poly, _, _ = A.decode(tok); npc = (1, 2, 3)[poly]; cnt = (0, 2, 4, 8, 12)[dens]
    nst = int(np.clip(round(cnt / npc), 1, 16)); return nst if r == 4 else nst * npc


def metrics(plan):
    """plan [L,R] -> excerpt metrics over the free roles."""
    ex = plan[EX0:EX0 + EXN]; act = ex[:, list(FREE)] > 0
    notes = sum(n_notes_tok(int(ex[b, r]), r) for b in range(EXN) for r in FREE if ex[b, r] > 0)
    dens = [A.decode(int(ex[b, r]))[0] for b in range(EXN) for r in FREE if ex[b, r] > 0]
    pf = plan[:, list(FREE)]
    ss = {L: float(np.mean([(pf[t] == pf[t - L]).all() for t in range(L, len(pf))])) for L in (4, 8)}
    return {"empty": bool(notes == 0), "notes": int(notes), "bar_act": float(act.any(1).mean()),
            "role_act": act.mean(0).tolist(), "mean_dens": float(np.mean(dens)) if dens else None,
            "ss4": ss[4], "ss8": ss[8], "full_act": float((plan[1:, list(FREE)] > 0).any(1).mean())}


def summarize(rows):
    e = np.array([r["empty"] for r in rows]); n = np.array([r["notes"] for r in rows]); ba = np.array([r["bar_act"] for r in rows])
    ra = np.array([r["role_act"] for r in rows]); md = [r["mean_dens"] for r in rows if r["mean_dens"] is not None]
    return {"n": len(rows), "empty_rate": round(float(e.mean()), 4), "empty_se": round(float(e.std() / np.sqrt(len(e))), 4),
            "low_rate(bar_act<0.3)": round(float((ba < 0.3).mean()), 4), "bar_act": round(float(ba.mean()), 4),
            "notes_median": float(np.median(n)), "notes_mean": round(float(n.mean()), 1),
            "role_act[body,motion,drums]": [round(float(v), 3) for v in ra.mean(0)], "mean_dens_active": round(float(np.mean(md)), 3) if md else None,
            "ss4": round(float(np.mean([r["ss4"] for r in rows])), 4), "ss8": round(float(np.mean([r["ss8"] for r in rows])), 4),
            "full_act": round(float(np.mean([r["full_act"] for r in rows])), 4)}


def cmd_sample(spec, out, cfg="base", seeds=5, K=1, subset="all", kw_head=None):
    net, info = load(spec); test, bar0, _, _ = data()
    if CFGS[cfg].get("bar0") == "head":
        HEAD["net"] = net; HEAD["m"] = Bar0Head(net); HEAD["m"].load_state_dict(torch.load(kw_head, weights_only=True)); HEAD["m"].eval()
    if subset == "art1":
        test = [s for s in test if s["art1_rule"]]
    c = dict(CFGS[cfg]); rej = c.pop("reject", False); pos = c.pop("posreal", False); K = 8 if rej else 1
    tok = np.stack([s["tok"] for s in test]); lens = [s["len"] for s in test]; N = len(test); t0 = time.time(); rows = []; per = []
    for sd in range(seeds):
        gen = torch.Generator(); gen.manual_seed(int(hashlib.sha256(f"arr-empty|{cfg}|{sd}".encode()).hexdigest()[:8], 16))
        plans = [None] * N; tries = np.zeros(N, int); todo = np.arange(N)
        for k in range(K):
            P, zc = sample_batch(net, tok[todo], gen, bar0_pool=bar0, oracle0=tok[todo, 0], lens=[lens[j] for j in todo] if pos else None, **c)
            nxt = []
            for a, j in enumerate(todo):
                plans[j] = P[a]; tries[j] += 1
                if rej and metrics(P[a])["empty"] and k < K - 1:
                    nxt.append(j)
            todo = np.array(nxt, int)
            if not len(todo):
                break
        for j in range(N):
            m = metrics(plans[j]); m.update({"song": test[j]["name"], "seed": sd, "tries": int(tries[j])}); rows.append(m)
        per.append(summarize(rows[-N:])["empty_rate"])
    res = {"cfg": cfg, "opts": CFGS[cfg], "model": info, "seeds": seeds, "subset": subset, "n_songs": N, "summary": summarize(rows),
           "empty_rate_per_seed": per, "mean_tries": float(np.mean([r["tries"] for r in rows])), "seconds": round(time.time() - t0, 1),
           "per_song_empty": {s["name"]: float(np.mean([r["empty"] for r in rows if r["song"] == s["name"]])) for s in test}}
    json.dump(res, open(out, "w"), indent=1); print(cfg, info["ckpt_sha256"][:8], json.dumps(res["summary"]), res["seconds"], flush=True)


def cmd_orig(out, subset="all"):
    test, _, _, _ = data()
    if subset == "art1":
        test = [s for s in test if s["art1_rule"]]
    rows = [dict(metrics(s["tok"]), song=s["name"]) for s in test]
    res = {"cfg": "O", "subset": subset, "n_songs": len(test), "summary": summarize(rows), "per_song_empty": {r["song"]: float(r["empty"]) for r in rows}}
    json.dump(res, open(out, "w"), indent=1); print("O", json.dumps(res["summary"]))


def cmd_calib(spec, out, n=0):
    """teacher-forced marginal P(free role r inactive at bar t) under the full model (joint repeat + per-role mixture),
    compared with the truth, overall and by context (free roles empty in all previous bars or not)."""
    net, info = load(spec); test, _, toks, (F, M, lens, split, st) = data(min_len=2)
    sl = [toks(s["i"], s["len"]) for s in test]; acc = {}
    with torch.no_grad():
        for i in range(0, len(sl), 64):
            ch = sl[i:i + 64]; Lm = max(len(c) for c in ch); x = np.zeros((len(ch), Lm, R), np.int64); m = np.zeros((len(ch), Lm), bool); p = np.zeros((len(ch), Lm, 4), np.float32)
            for k, c in enumerate(ch):
                x[k, :len(c)] = c; m[k, :len(c)] = True; p[k, :len(c)] = A.pos_feats(len(c))
            x, p = torch.tensor(x), torch.tensor(p); pin = torch.cat([p[:, 1:], p[:, -1:]], 1); xi, tg = x[:, :-1], x[:, 1:]
            h, lg, lpi = net.core(xi, pin[:, :-1]); gates = net.gate(h).view(*xi.shape[:2], R, len(LAGS) + 1).softmax(-1)
            p0 = gates[..., 0] * lg.softmax(-1)[..., 0]           # generator part, P(token 0)
            rep0 = torch.zeros_like(p0); jp = lpi.exp()
            for j, Lg in enumerate(LAGS):
                k = min(Lg - 1, xi.shape[1]); src = torch.cat([torch.zeros_like(xi[:, :k]), xi[:, :xi.shape[1] - k]], 1) if Lg > 1 else xi
                vm = (torch.arange(xi.shape[1])[None, :] >= Lg - 1).float()[..., None]
                p0 = p0 + gates[..., j + 1] * vm * (src == 0).float(); rep0 = rep0 + jp[..., j + 1:j + 2] * vm * (src == 0).float()
            pin0 = jp[..., :1] * p0 + rep0                       # marginal P(role inactive) (joint repeat copies the whole bar)
            free_hist_empty = (torch.cumsum((xi[..., list(FREE)] > 0).any(-1).int(), 1) == 0)  # all previous bars' free roles empty
            # P(all free roles inactive) approx under generate: product over roles of p0 (roles independent given h) + repeat part
            pall = jp[..., 0] * torch.prod(p0[..., list(FREE)], -1)
            for j, Lg in enumerate(LAGS):
                k = min(Lg - 1, xi.shape[1]); src = torch.cat([torch.zeros_like(xi[:, :k]), xi[:, :xi.shape[1] - k]], 1) if Lg > 1 else xi
                vm = (torch.arange(xi.shape[1])[None, :] >= Lg - 1).float()
                pall = pall + jp[..., j + 1] * vm * (src[..., list(FREE)] == 0).all(-1).float()
            truth_all = (tg[..., list(FREE)] == 0).all(-1).float(); mm = torch.tensor(m[:, 1:])
            for ctx, cm in (("all", mm), ("hist_empty", mm & free_hist_empty), ("hist_nonempty", mm & ~free_hist_empty)):
                a = acc.setdefault(ctx, {"n": 0, "pred_all": 0.0, "true_all": 0.0, "pred_r": np.zeros(3), "true_r": np.zeros(3)})
                a["n"] += int(cm.sum()); a["pred_all"] += float(pall[cm].sum()); a["true_all"] += float(truth_all[cm].sum())
                for q, r in enumerate(FREE):
                    a["pred_r"][q] += float(pin0[..., r][cm].sum()); a["true_r"][q] += float((tg[..., r] == 0)[cm].float().sum())
            # bits per free-role-empty event: log-loss of the all-free-empty indicator, split by truth
    res = {"model": info, "n_songs": len(sl)}
    for ctx, a in acc.items():
        res[ctx] = {"bars": a["n"], "P_all_free_empty_pred": round(a["pred_all"] / a["n"], 4), "P_all_free_empty_true": round(a["true_all"] / a["n"], 4),
                    "P_role_empty_pred[body,motion,drums]": (a["pred_r"] / a["n"]).round(4).tolist(), "P_role_empty_true": (a["true_r"] / a["n"]).round(4).tolist()}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


def cmd_check(sspec, bspec, root="/home/claude/data/pdmx"):
    """ART-1 songs: art1_prep.sample_conditional with the ART-1 seeds -> free notes in the excerpt (realizer), to confirm
    this setup reproduces the 0-note pattern in PREREG-ART1 §3 (S: song 6; B: songs 0, 2, 7) without reading key/manifests."""
    st = json.load(open(ROOT / "var/art1/stimuli.json")); C = np.load(ROOT / "var/arr/run1/rhythm_centers.npy"); _, _, toks, (F, M, lens, split, stt) = data()
    nm = {str(n): i for i, n in enumerate(np.load(ROOT / "var/arr/arr1.npz")["names"])}; out = {}
    for c, spec in (("S", sspec), ("B", bspec)):
        net, info = load(spec); out[c] = []
        for s in st["songs"]:
            path = str(Path(root) / s["name"]); groups = A.role_notes(path); tok = A.plan_tokens(path, C)[:L_PLAN]
            same = bool((tok == toks(nm[s["name"]], L_PLAN)).all())
            plan, zc = A.sample_conditional(net, tok, s["samp_seed"]); notes = A.realize(plan, groups, C, song_key=s["name"])
            nfree = sum(1 for r, on, off, p, v in notes if r in FREE and 4 * EX0 <= on < 4 * (EX0 + EXN))
            out[c].append({"k": s["k"], "free_notes_realizer": nfree, "free_notes_formula": metrics(plan)["notes"], "npz_tokens_equal": same,
                           "orig_free_notes": metrics(tok)["notes"], "bar0_free": tok[0, list(FREE)].tolist()})
            print(c, out[c][-1], flush=True)
    json.dump(out, open(ROOT / "var/arr-empty/check.json", "w"), indent=1)


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if "=" not in v]; kw = dict(v.split("=", 1) for v in sys.argv[1:] if "=" in v)
    if a[0] == "check":
        cmd_check(a[1], a[2])
    elif a[0] == "calib":
        cmd_calib(a[1], a[2])
    elif a[0] == "sample":
        cmd_sample(a[1], a[2], kw.get("cfg", "base"), int(kw.get("seeds", 5)), subset=kw.get("subset", "all"), kw_head=kw.get("head"))
    elif a[0] == "head":
        cmd_head(a[1], a[2])
    elif a[0] == "orig":
        cmd_orig(a[1], kw.get("subset", "all"))
