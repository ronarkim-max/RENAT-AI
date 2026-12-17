"""ARR-3 (research/genesis/arr-2026-12-17/PREREG-ARR3.md): joint whole-bar return decision on top of ARR-2.
Self-contained copy of the needed parts of scripts/arr/arr1.py (data, tokens, baselines, T1-T3), so it runs on the PC.
  python arr_train.py <data.npz> <out_dir> [max_songs_per_split epochs n_plans]   (extra args only for smoke tests)
Writes out_dir/arr3.json (arr1.json fields + ARR-3 fields), arr3_gru.pt, rhythm_centers.npy."""
import json
import sys
import time
from pathlib import Path

import numpy as np

LAGS = [1, 2, 4, 8, 16]
R = 5
AUX_W = 0.5


def tokens(F, M, centers, chunk=20000):
    """F [N,5,5], M [N,5] -> tokens [N,5] (0 = inactive). Same as arr1.py, computed in row chunks to bound memory."""
    if len(F) > chunk:
        return np.concatenate([tokens(F[i:i + chunk], M[i:i + chunk], centers, chunk) for i in range(0, len(F), chunk)])
    bits = ((M[..., None] >> np.arange(16)) & 1).astype(np.float32)
    d = ((bits[..., None, :] - centers[None, None]) ** 2).sum(-1); rc = d.argmin(-1)
    tok = 1 + (((F[..., 1] * 3 + F[..., 2]) * 7 + F[..., 3]) * 32 + rc)
    return np.where(F[..., 0] > 0, tok, 0)


def pos_feats(l):
    b = np.arange(l); return np.stack([b % 4 / 3, b % 8 / 7, b % 16 / 15, b / max(1, l - 1)], 1).astype(np.float32)


def run(data, out_dir, max_songs=None, epochs=6, n_plans=200):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2); torch.manual_seed(0); rng = np.random.default_rng(0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t00 = time.time()
    print("device", dev, flush=True)
    D = np.load(data); F, M, lens, split = D["F"], D["M"], D["lens"], D["split"]; starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    songs = {s: [(starts[i], lens[i]) for i in np.where(split == s)[0]] for s in ("train", "val", "test", "ood")}
    if max_songs:
        songs = {s: v[:max_songs] for s, v in songs.items()}
    tr_rows = np.concatenate([np.arange(a, a + l) for a, l in songs["train"]]); act = F[tr_rows][..., 0] > 0
    B = ((M[tr_rows][act][:, None] >> np.arange(16)) & 1).astype(np.float32); B = B[rng.choice(len(B), min(200000, len(B)), replace=False)]
    C = B[rng.choice(len(B), 32, replace=False)].copy()
    for _ in range(25):  # k-means, train split only (same code/seed as ARR-1/2); chunked to bound memory, same result
        a = np.concatenate([((B[i:i + 20000, None] - C[None]) ** 2).sum(-1).argmin(1) for i in range(0, len(B), 20000)])
        for k in range(32):
            if (a == k).any():
                C[k] = B[a == k].mean(0)
    if max_songs:  # smoke test: tokenise only the rows used
        rows = np.concatenate([np.arange(a, a + l) for v in songs.values() for a, l in v]); T = np.zeros(F.shape[:2], np.int64)
        T[rows] = tokens(F[rows], M[rows], C); V = 3360
    else:
        T = tokens(F, M, C); V = int(T.max()) + 1
    print("vocab", V, "kmeans s", round(time.time() - t00), flush=True)
    seqs = {s: [T[a:a + l] for a, l in v] for s, v in songs.items()}

    # ---- baselines (fit on train), identical to arr1.py ----
    uni = np.ones((R, V)); same = np.zeros(R); tot = np.zeros(R); bi = [dict() for _ in range(R)]
    for s in seqs["train"]:
        for r in range(R):
            np.add.at(uni[r], s[:, r], 1); same[r] += (s[1:, r] == s[:-1, r]).sum(); tot[r] += len(s) - 1
            for t in range(2, len(s)):
                k = (s[t - 2, r], s[t - 1, r]); dd = bi[r].setdefault(k, {}); dd[s[t, r]] = dd.get(s[t, r], 0) + 1
    uni = uni / uni.sum(1, keepdims=True); ps = same / tot
    big1 = [dict() for _ in range(R)]
    for s in seqs["train"]:
        for r in range(R):
            for t in range(1, len(s)):
                dd = big1[r].setdefault(s[t - 1, r], {}); dd[s[t, r]] = dd.get(s[t, r], 0) + 1

    def p_markov(r, h2, h1, x):
        d2 = bi[r].get((h2, h1)); d1 = big1[r].get(h1)
        p1 = ((d1.get(x, 0) + 0.5 * uni[r][x] * 50) / (sum(d1.values()) + 25)) if d1 else uni[r][x]
        if d2:
            n = sum(d2.values()); return (d2.get(x, 0) + 5 * p1) / (n + 5)
        return p1

    def baseline_bits(name, sl):
        tot_b = 0.0; n = 0
        for s in sl:
            for t in range(1, len(s)):
                for r in range(R):
                    x = s[t, r]
                    if name == "uni":
                        p = uni[r][x]
                    elif name == "repeat":
                        p = ps[r] * (x == s[t - 1, r]) + (1 - ps[r]) * uni[r][x]
                    else:
                        p = p_markov(r, s[t - 2, r] if t >= 2 else 0, s[t - 1, r], x)
                    tot_b -= np.log2(max(p, 1e-12)); n += 1
        return tot_b / n

    # ---- ARR-3 net: ARR-2 GRU + per-role pointer/copy + joint whole-bar return choice ----
    def shifted(x, L):
        """bar (t+1-L) aligned to input index t, i.e. the lag-L copy source for the bar being predicted."""
        k = min(L - 1, x.shape[1])
        return torch.cat([torch.zeros_like(x[:, :k]), x[:, :x.shape[1] - k]], 1) if L > 1 else x

    def valid_mask(x, L):
        return (torch.arange(x.shape[1], device=x.device)[None, :] >= L - 1)  # [1,T]

    class Net(torch.nn.Module):
        def __init__(s, V, E=48, H=192):
            super().__init__(); s.emb = torch.nn.Embedding(V, E); s.gru = torch.nn.GRU(R * E + 4 + len(LAGS), H, batch_first=True); s.proj = torch.nn.Linear(H, R * E)
            s.bias = torch.nn.Parameter(torch.zeros(R, V)); s.V = V; s.E = E
            s.gate = torch.nn.Linear(H, R * (len(LAGS) + 1))      # ARR-2 per-role copy gates
            s.joint = torch.nn.Linear(H, 1 + len(LAGS))           # ARR-3 joint: generate | repeat bar t-L (all roles)

        def rep_feats(s, x):
            """whole-bar return indicators of each INPUT bar: equals the bar L earlier."""
            fs = []
            for L in LAGS:
                k = min(L, x.shape[1]); prev = torch.cat([torch.full_like(x[:, :k], -1), x[:, :x.shape[1] - k]], 1)
                fs.append((prev == x).all(-1).float())
            return torch.stack(fs, -1)

        def core(s, x, p):
            e = s.emb(x).flatten(2); h, _ = s.gru(torch.cat([e, p, s.rep_feats(x)], -1)); q = s.proj(h).view(*x.shape[:2], R, s.E)
            lg = q @ s.emb.weight.T + s.bias
            jl = s.joint(h)
            inval = torch.stack([~valid_mask(x, L).expand(x.shape[0], -1) for L in LAGS], -1)
            jl = torch.cat([jl[..., :1], jl[..., 1:].masked_fill(inval, -1e9)], -1)
            return h, lg, jl.log_softmax(-1)

        def role_mix(s, x, h, lg, tgt):
            """ARR-2 per-role mixture. tgt None -> full log-dist [B,T,R,V]; else log p(tgt) [B,T,R]."""
            gates = s.gate(h).view(*x.shape[:2], R, len(LAGS) + 1).softmax(-1)
            if tgt is None:
                mix = gates[..., :1] * lg.softmax(-1)
            else:
                mix = gates[..., 0] * lg.log_softmax(-1).gather(-1, tgt[..., None])[..., 0].exp()
            for j, L in enumerate(LAGS):
                src = shifted(x, L); g = gates[..., j + 1] * valid_mask(x, L)[..., None].float()
                mix = mix.scatter_add(-1, src[..., None], g[..., None]) if tgt is None else mix + g * (src == tgt).float()
            return (mix + 1e-6).log()

        def logp_bar(s, x, p, tgt):
            """exact log p(whole target bar) [B,T] and the joint log-pi [B,T,1+L] plus repeat labels [B,T,L]."""
            h, lg, lpi = s.core(x, p)
            lp_gen = s.role_mix(x, h, lg, tgt).sum(-1)
            eq = torch.stack([(shifted(x, L) == tgt).all(-1) & valid_mask(x, L) for L in LAGS], -1).float()
            comps = torch.cat([(lpi[..., :1] + lp_gen[..., None]), lpi[..., 1:] + eq.clamp_min(1e-12).log()], -1)
            return torch.logsumexp(comps, -1), lpi, eq

    net = Net(V).to(dev); npar = sum(p.numel() for p in net.parameters()); print("params", npar, flush=True); assert npar <= 1_500_000, npar
    opt = torch.optim.Adam(net.parameters(), 2e-3)

    def batches(sl, bs=64, shuffle=True):
        idx = rng.permutation(len(sl)) if shuffle else np.arange(len(sl))
        for i in range(0, len(sl), bs):
            ch = [sl[j] for j in idx[i:i + bs]]; L = max(len(c) for c in ch); x = np.zeros((len(ch), L, R), np.int64); m = np.zeros((len(ch), L), np.float32); p = np.zeros((len(ch), L, 4), np.float32)
            for k, c in enumerate(ch):
                x[k, :len(c)] = c; m[k, :len(c)] = 1; p[k, :len(c)] = pos_feats(len(c))
            yield torch.tensor(x, device=dev), torch.tensor(m, device=dev), torch.tensor(p, device=dev)

    def step_terms(x, m, p):
        pin = torch.cat([p[:, 1:], p[:, -1:]], 1)
        lpb, lpi, eq = net.logp_bar(x[:, :-1], pin[:, :-1], x[:, 1:]); mm = m[:, 1:]
        return lpb, lpi, eq, mm

    def gru_bits(sl, want_pi=False):
        net.eval(); tb = 0.0; n = 0; pis = torch.zeros(1 + len(LAGS), device=dev); nb = 0.0
        with torch.no_grad():
            for x, m, p in batches(sl, 128, False):
                lpb, lpi, _, mm = step_terms(x, m, p)
                tb -= (lpb * mm).sum().item() / np.log(2); n += mm.sum().item() * R
                pis += (lpi.exp() * mm[..., None]).sum((0, 1)); nb += mm.sum().item()
        net.train(); return (tb / n, (pis / nb).tolist()) if want_pi else tb / n

    t0 = time.time(); nbatch = (len(seqs["train"]) + 63) // 64
    for ep in range(epochs):
        for bi_, (x, m, p) in enumerate(batches(seqs["train"])):
            lpb, lpi, eq, mm = step_terms(x, m, p)
            nll = -(lpb * mm).sum() / mm.sum()
            pl = lpi[..., 1:].exp().clamp(1e-6, 1 - 1e-6); vm = torch.stack([valid_mask(x[:, :-1], L).expand_as(mm) for L in LAGS], -1).float() * mm[..., None]
            bce = -((eq * pl.log() + (1 - eq) * (1 - pl).log()) * vm).sum() / vm.sum().clamp_min(1)
            loss = nll + AUX_W * bce
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if bi_ % 25 == 0:
                print(f"ep {ep} batch {bi_}/{nbatch} nll {nll.item():.3f} bce {bce.item():.3f} {round(time.time() - t0)}s", flush=True)
        print("epoch", ep, "val bits", round(gru_bits(seqs["val"]), 4), round(time.time() - t0), flush=True)
    res = {"experiment": "ARR-3", "params": int(npar), "vocab": V, "n_songs": {k: len(v) for k, v in seqs.items()}, "device": str(dev)}
    for sname in ("test", "ood"):
        b = {nm: baseline_bits(nm, seqs[sname]) for nm in ("uni", "repeat", "markov")}; g, pi = gru_bits(seqs[sname], True); best = min(b.values())
        res[sname] = {"baselines_bits": {k: round(v, 4) for k, v in b.items()}, "gru_bits": round(g, 4), "gain_vs_best": round(1 - g / best, 4),
                      "mean_pi": {"gen": round(pi[0], 4), **{str(L): round(pi[j + 1], 4) for j, L in enumerate(LAGS)}}}
        print(sname, res[sname], round(time.time() - t00), flush=True)
    res["T1_met"] = res["test"]["gain_vs_best"] >= 0.05; res["T2_met"] = res["ood"]["gain_vs_best"] >= 0.03

    # ---- T3 ----
    train_win = set()
    for s in seqs["train"]:
        for t in range(len(s) - 7):
            train_win.add(s[t:t + 8].tobytes())
    njoint = {"gen": 0, **{str(L): 0 for L in LAGS}}

    def sample_gru(L=32):
        out_ = [seqs["train"][rng.integers(len(seqs["train"]))][0].copy()]; net.eval()
        with torch.no_grad():
            for t in range(1, L):
                x = torch.tensor(np.array(out_)[None], device=dev); p = torch.tensor(pos_feats(L)[1:t + 1][None], device=dev)
                h, lg, lpi = net.core(x, p)
                z = int(torch.distributions.Categorical(logits=lpi[0, -1]).sample().item())
                if z > 0:
                    lag = LAGS[z - 1]; assert t - lag >= 0; out_.append(out_[t - lag].copy()); njoint[str(lag)] += 1
                else:
                    lo = net.role_mix(x, h, lg, None)[0, -1]
                    out_.append(torch.distributions.Categorical(logits=lo).sample().cpu().numpy()); njoint["gen"] += 1
        return np.array(out_)

    def sample_markov(L=32):
        s0 = seqs["train"][rng.integers(len(seqs["train"]))]; out_ = [s0[0].copy(), s0[1].copy()]
        for t in range(2, L):
            row = []
            for r in range(R):
                d2 = bi[r].get((out_[-2][r], out_[-1][r])); d1 = big1[r].get(out_[-1][r])
                d = d2 or d1
                if d:
                    ks = list(d); w = np.array([d[k] for k in ks], float); row.append(ks[rng.choice(len(ks), p=w / w.sum())])
                else:
                    row.append(rng.choice(V, p=uni[r]))
            out_.append(np.array(row))
        return np.array(out_)

    def stats(plans, lags=(4, 8)):
        cp = np.mean([np.mean([pl[t:t + 8].tobytes() in train_win for t in range(len(pl) - 7)]) for pl in plans])
        ss = {lag: float(np.mean([np.mean([(pl[t] == pl[t - lag]).all() for t in range(lag, len(pl))]) for pl in plans])) for lag in lags}
        return float(cp), ss
    test32 = [s[:32] for s in seqs["test"] if len(s) >= 32]; _, sst = stats(test32, (1, 2, 4, 8, 16))
    gplans = [sample_gru() for _ in range(n_plans)]; cg, ssg = stats(gplans, (1, 2, 4, 8, 16)); cm, ssm = stats([sample_markov() for _ in range(n_plans)])
    for pl in gplans:
        assert pl.dtype.kind == "i" and pl.shape == (32, R)
    arr2_gap = {4: 0.0834, 8: 0.0459}
    gap = {l: abs(ssg[l] - sst[l]) for l in (4, 8)}
    res["T3"] = {"copy_rate_gru": round(cg, 4), "copy_rate_markov": round(cm, 4), "selfsim_test": sst, "selfsim_gru": ssg, "selfsim_markov": ssm,
                 "met": bool(cg <= 0.05 and all(abs(ssg[l] - sst[l]) < abs(ssm[l] - sst[l]) for l in (4, 8))),
                 "joint_choices_sampled": njoint}
    res["ARR3_primary"] = {
        "c1_test_bits": res["test"]["gru_bits"], "c1_test_max": round(3.2747 * 1.02, 4), "c1_ood_bits": res["ood"]["gru_bits"], "c1_ood_max": round(2.9245 * 1.02, 4),
        "c1_met": bool(res["test"]["gru_bits"] <= 3.2747 * 1.02 and res["ood"]["gru_bits"] <= 2.9245 * 1.02),
        "c2_gap": {str(l): round(gap[l], 4) for l in (4, 8)}, "c2_gap_arr2": {str(l): arr2_gap[l] for l in (4, 8)},
        "c2_reduction": {str(l): round(1 - gap[l] / arr2_gap[l], 4) for l in (4, 8)},
        "c2_met": bool(all(gap[l] <= 0.5 * arr2_gap[l] for l in (4, 8))),
        "c3_copy_rate": round(cg, 4), "c3_met": bool(cg <= 0.05)}
    res["ARR3_primary"]["all_met"] = bool(res["ARR3_primary"]["c1_met"] and res["ARR3_primary"]["c2_met"] and res["ARR3_primary"]["c3_met"])
    res["seconds"] = round(time.time() - t00)
    torch.save(net.state_dict(), out / "arr3_gru.pt"); np.save(out / "rhythm_centers.npy", C)
    json.dump(res, open(out / "arr3.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], *(int(v) for v in a[2:5]))
