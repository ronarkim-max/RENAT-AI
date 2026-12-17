"""ARR-3 (research/genesis/arr-2026-12-17/PREREG-ARR3.md): joint whole-bar return decision on top of ARR-2.
ARR-4 (PREREG-ARR4.md), selected with the extra argument variant=4: same model, auxiliary BCE removed, and one
post-hoc temperature on the joint pi fitted on the VALIDATION split (sampled vs real val self-similarity, lags 1-16).
variant=3 (default) reproduces ARR-3 unchanged.
Self-contained copy of the needed parts of scripts/arr/arr1.py (data, tokens, baselines, T1-T3), so it runs on the PC.
  python arr_train.py <data.npz> <out_dir> [max_songs_per_split epochs n_plans] [variant=3|4] [seeds=101,102] [samp=1001,1002]
  (ints only for smoke tests; seeds/samp = ARR-4R training seeds (out_dir/seed<N>) and extra test sampling seeds)
Writes out_dir/arr3.json (arr4.json for variant 4) (arr1.json fields + ARR-3 fields), arr3_gru.pt, rhythm_centers.npy.
ARR-6 options (PREREG-ARR6.md; defaults unchanged):
  centers=<rhythm_centers.npy>  reuse saved centres (no k-means iterations; the k-means rng draws are still made so the
                                rng stream is identical) and fix V to ARR-1's 3360 (raised only if a token >= 3360 occurs)
  eval_names=<arr1.npz>         primary val/test/ood = the songs of the data npz whose names are in that npz's
                                val/test/ood split (all must be found); the data's own full test/ood is reported as
                                "secondary_all"; data split "trainleak" (and any other non-standard split) is ignored."""
import json
import sys
import time
from pathlib import Path

import numpy as np

LAGS = [1, 2, 4, 8, 16]
R = 5
AUX_W = 0.5  # ARR-3; ARR-4 uses 0
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]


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


V_ARR1 = 3360  # vocab of arr1.npz with ARR-1's centres (arr1..arr4.json "vocab")


def run(data, out_dir, max_songs=None, epochs=6, n_plans=200, variant=3, train_seed=None, samp_seeds=None, arch=None, centers=None, eval_names=None):
    # ARR-5 (PREREG-ARR5.md): arch = {E, H, NL, cap, lr, deadline_s, select, resume, tag}. None = ARR-4 behaviour exactly.
    A = {"E": 48, "H": 192, "NL": 1, "cap": 1_500_000, "lr": 2e-3, "deadline_s": 0, "select": "last", "resume": 0, "tag": None}
    A.update(arch or {})
    import torch
    aux_w = AUX_W if variant == 3 else 0.0; tag = A["tag"] or f"arr{variant}"; print("variant", variant, "aux_w", aux_w, flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2); torch.manual_seed(0); rng = np.random.default_rng(0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t00 = time.time()
    print("device", dev, flush=True)
    D = np.load(data); F, M, lens, split = D["F"], D["M"], D["lens"], D["split"]; starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    songs = {s: [(starts[i], lens[i]) for i in np.where(split == s)[0]] for s in ("train", "val", "test", "ood")}
    print("songs by split", {str(k): int(v) for k, v in zip(*np.unique(split, return_counts=True))}, "(only train/val/test/ood used)", flush=True)
    sec_all = None; ev_info = None
    if eval_names:  # ARR-6: primary eval = ARR-1's val/test/ood songs, matched by name, in data order
        names = D["names"]; En = np.load(eval_names); sec_all = {s: songs[s] for s in ("test", "ood")}; ev_info = {"file": str(eval_names)}
        trn = set(names[split == "train"].tolist())
        for s in ("val", "test", "ood"):
            want = set(En["names"][En["split"] == s].tolist()); idx = [i for i in range(len(names)) if names[i] in want]
            assert len(idx) == len(want), (s, len(want) - len(idx), "eval songs missing from data")
            assert not (want & trn), (s, "eval song in train split")
            songs[s] = [(starts[i], lens[i]) for i in idx]; ev_info[s] = len(idx)
        print("eval_names", ev_info, flush=True)
    if max_songs:
        songs = {s: v[:max_songs] for s, v in songs.items()}
    tr_rows = np.concatenate([np.arange(a, a + l) for a, l in songs["train"]]); act = F[tr_rows][..., 0] > 0
    B = ((M[tr_rows][act][:, None] >> np.arange(16)) & 1).astype(np.float32); B = B[rng.choice(len(B), min(200000, len(B)), replace=False)]
    C = B[rng.choice(len(B), 32, replace=False)].copy()
    for _ in range(0 if centers else 25):  # k-means, train split only (same code/seed as ARR-1/2); chunked to bound memory, same result
        a = np.concatenate([((B[i:i + 20000, None] - C[None]) ** 2).sum(-1).argmin(1) for i in range(0, len(B), 20000)])
        for k in range(32):
            if (a == k).any():
                C[k] = B[a == k].mean(0)
    if centers:  # ARR-6: ARR-1's saved centres (same tokenisation as ARR-1..5)
        C = np.load(centers).astype(np.float32); assert C.shape == (32, 16), C.shape
    if max_songs:  # smoke test: tokenise only the rows used
        rows = np.concatenate([np.arange(a, a + l) for v in songs.values() for a, l in v]); T = np.zeros(F.shape[:2], np.int64)
        T[rows] = tokens(F[rows], M[rows], C); V = 3360
    else:
        T = tokens(F, M, C); V = int(T.max()) + 1
        if centers:
            V = max(V_ARR1, V)
    if sec_all is not None and max_songs:
        sec_all = {s: v[:max_songs] for s, v in sec_all.items()}
    print("vocab", V, "kmeans s", round(time.time() - t00), flush=True)
    seqs = {s: [T[a:a + l] for a, l in v] for s, v in songs.items()}
    if sec_all is not None and max_songs:  # smoke: secondary rows may be untokenised; tokenise them
        rr = np.concatenate([np.arange(a, a + l) for v in sec_all.values() for a, l in v]); T[rr] = tokens(F[rr], M[rr], C)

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
        def __init__(s, V, E=48, H=192, NL=1):
            super().__init__(); s.emb = torch.nn.Embedding(V, E); s.gru = torch.nn.GRU(R * E + 4 + len(LAGS), H, num_layers=NL, batch_first=True, dropout=0.1 if NL > 1 else 0.0); s.proj = torch.nn.Linear(H, R * E)
            s.bias = torch.nn.Parameter(torch.zeros(R, V)); s.V = V; s.E = E
            s.gate = torch.nn.Linear(H, R * (len(LAGS) + 1))      # ARR-2 per-role copy gates
            s.joint = torch.nn.Linear(H, 1 + len(LAGS))           # ARR-3 joint: generate | repeat bar t-L (all roles)
            s.tau = 1.0                                           # ARR-4 post-hoc temperature on pi (1.0 = ARR-3)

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
            if s.tau != 1.0:  # softmax(log pi / tau) == softmax(logits / tau)
                jl = jl / s.tau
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

    if train_seed is not None:  # ARR-4R: reseed AFTER k-means/tokens (vocab unchanged); None = old behaviour
        torch.manual_seed(train_seed); rng = np.random.default_rng(train_seed); print("train_seed", train_seed, flush=True)
    net = Net(V, A["E"], A["H"], A["NL"]).to(dev); npar = sum(p.numel() for p in net.parameters()); print("params", npar, "arch", A, flush=True); assert npar <= A["cap"], npar
    opt = torch.optim.Adam(net.parameters(), A["lr"])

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

    def sample_batch(n, gen, L=32, frng=None):
        """ARR-4 batched sampler (same generative story as sample_gru): z ~ pi_tau; repeat -> copy bar t-L for all
        roles; generate -> the 5 roles from the ARR-2 per-role mixture at temperature 1. Returns (plans, joint counts)."""
        out_ = np.zeros((n, L, R), np.int64); cnt = np.zeros(1 + len(LAGS), np.int64)
        for k in range(n):
            out_[k, 0] = seqs["train"][(frng or rng).integers(len(seqs["train"]))][0]
        xs = torch.tensor(out_, device=dev); pp = torch.tensor(pos_feats(L)[None], device=dev).expand(n, -1, -1); net.eval()
        with torch.no_grad():
            for t in range(1, L):
                x = xs[:, :t]; h, lg, lpi = net.core(x, pp[:, 1:t + 1])
                z = torch.multinomial(lpi[:, -1].exp(), 1, generator=gen)[:, 0]
                gates = net.gate(h[:, -1]).view(n, R, len(LAGS) + 1).softmax(-1)
                mix = gates[..., :1] * lg[:, -1].softmax(-1)
                for j, Lg in enumerate(LAGS):
                    if t >= Lg:
                        mix = mix.scatter_add(-1, xs[:, t - Lg][..., None], gates[..., j + 1:j + 2])
                gtok = torch.multinomial((mix + 1e-6).view(n * R, -1), 1, generator=gen).view(n, R)
                rep_bar = torch.stack([xs[:, max(t - Lg, 0)] for Lg in LAGS], 1)  # [n, lags, R]
                zz = (z - 1).clamp_min(0); src = rep_bar[torch.arange(n, device=dev), zz]
                assert all(t >= LAGS[int(v) - 1] for v in z[z > 0].tolist())
                xs[:, t] = torch.where((z > 0)[:, None], src, gtok)
                cnt += np.bincount(z.cpu().numpy(), minlength=1 + len(LAGS))
        net.train(); return list(xs.cpu().numpy()), cnt

    t0 = time.time(); nbatch = (len(seqs["train"]) + 63) // 64
    ck = out / "ckpt.pt"; ep0 = 0; best = (float("inf"), -1, None); val_curve = []; stopped = None
    if A["resume"] and ck.exists():  # --resume: continue from the last finished epoch (same out_dir)
        st = torch.load(ck, map_location=dev, weights_only=False); net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        ep0 = st["ep"] + 1; best = st["best"]; val_curve = st["val_curve"]; rng = st["rng"]; torch.set_rng_state(st["trng"].cpu()); print("resumed at epoch", ep0, flush=True)
    for ep in range(ep0, epochs):
        if A["deadline_s"] and time.time() - t00 > A["deadline_s"]:
            stopped = ep; print("self-deadline reached before epoch", ep, flush=True); break
        for bi_, (x, m, p) in enumerate(batches(seqs["train"])):
            lpb, lpi, eq, mm = step_terms(x, m, p)
            nll = -(lpb * mm).sum() / mm.sum()
            pl = lpi[..., 1:].exp().clamp(1e-6, 1 - 1e-6); vm = torch.stack([valid_mask(x[:, :-1], L).expand_as(mm) for L in LAGS], -1).float() * mm[..., None]
            bce = -((eq * pl.log() + (1 - eq) * (1 - pl).log()) * vm).sum() / vm.sum().clamp_min(1)
            loss = nll + aux_w * bce
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if bi_ % 25 == 0:
                print(f"ep {ep} batch {bi_}/{nbatch} nll {nll.item():.3f} bce {bce.item():.3f} {round(time.time() - t0)}s", flush=True)
        vb = gru_bits(seqs["val"]); val_curve.append(round(vb, 4)); print("epoch", ep, "val bits", round(vb, 4), round(time.time() - t0), flush=True)
        if A["select"] == "val" and vb < best[0]:
            best = (vb, ep, {k: v.detach().clone() for k, v in net.state_dict().items()})
        if A["resume"] or A["deadline_s"]:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best, "val_curve": val_curve, "rng": rng, "trng": torch.get_rng_state()}, ck)
    if A["select"] == "val" and best[2] is not None:  # validation-only epoch choice (no test number used)
        net.load_state_dict(best[2]); print("selected epoch", best[1], "val bits", round(best[0], 4), flush=True)
    tau_curve = None
    if variant == 4:  # ---- ARR-4 calibration of tau on VALIDATION only ----
        val32 = [s[:32] for s in seqs["val"] if len(s) >= 32]
        ssv = {lag: float(np.mean([np.mean([(pl[t] == pl[t - lag]).all() for t in range(lag, len(pl))]) for pl in val32])) for lag in LAGS}
        gcal = torch.Generator(device=dev); gcal.manual_seed(1); tau_curve = []
        for tau in TAU_GRID:
            net.tau = tau; pls, _ = sample_batch(n_plans, gcal)
            ss = {lag: float(np.mean([np.mean([(pl[t] == pl[t - lag]).all() for t in range(lag, len(pl))]) for pl in pls])) for lag in LAGS}
            obj = float(np.mean([abs(ss[l] - ssv[l]) for l in LAGS])); tau_curve.append({"tau": tau, "objective": round(obj, 5), "selfsim_val_sampled": ss})
            print("tau", tau, "obj", round(obj, 4), {l: round(v, 3) for l, v in ss.items()}, round(time.time() - t00), flush=True)
        best_tau = min(tau_curve, key=lambda d: (d["objective"], abs(d["tau"] - 1)))["tau"]; net.tau = 1.0
        diag = {sn: gru_bits(seqs[sn], True) for sn in ("test", "ood")}  # diagnostic: BCE removal alone (tau 1)
        diag_bits = {sn: round(v[0], 4) for sn, v in diag.items()}
        diag_pi = {sn: {"gen": round(v[1][0], 4), **{str(L): round(v[1][j + 1], 4) for j, L in enumerate(LAGS)}} for sn, v in diag.items()}
        net.tau = best_tau; print("chosen tau", best_tau, "tau1 bits", diag_bits, flush=True)
    res = {"experiment": "ARR-3" if variant == 3 else "ARR-4", "params": int(npar), "vocab": V, "n_songs": {k: len(v) for k, v in seqs.items()}, "device": str(dev),
           "centers": str(centers) if centers else None, "eval_names": ev_info,
           "arch": A, "val_curve": val_curve, "selected_epoch": best[1] if A["select"] == "val" else len(val_curve) - 1, "deadline_stop_before_epoch": stopped,
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "dtype": "float32"}}
    for sname in ("test", "ood"):
        b = {nm: baseline_bits(nm, seqs[sname]) for nm in ("uni", "repeat", "markov")}; g, pi = gru_bits(seqs[sname], True); best = min(b.values())
        res[sname] = {"baselines_bits": {k: round(v, 4) for k, v in b.items()}, "gru_bits": round(g, 4), "gain_vs_best": round(1 - g / best, 4),
                      "mean_pi": {"gen": round(pi[0], 4), **{str(L): round(pi[j + 1], 4) for j, L in enumerate(LAGS)}}}
        print(sname, res[sname], round(time.time() - t00), flush=True)
    if sec_all is not None:  # ARR-6 secondary: the data's own full test/ood (all meters), GRU bits at the chosen tau
        res["secondary_all"] = {s: {"n_songs": len(v), "gru_bits": round(gru_bits([T[a:a + l] for a, l in v]), 4)} for s, v in sec_all.items()}
        print("secondary_all", res["secondary_all"], flush=True)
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
    if variant == 3:
        gplans = [sample_gru() for _ in range(n_plans)]
    else:
        gt = torch.Generator(device=dev); gt.manual_seed(2); gplans, c = sample_batch(n_plans, gt)
        njoint.update({"gen": int(c[0]), **{str(L): int(c[j + 1]) for j, L in enumerate(LAGS)}})
        tsv = net.tau; net.tau = 1.0; gd = torch.Generator(device=dev); gd.manual_seed(3); dpl, dc = sample_batch(n_plans, gd); net.tau = tsv
        _, ssd = stats(dpl, (1, 2, 4, 8, 16))
        res["ARR4_calibration"] = {"tau_grid": TAU_GRID, "tau_curve": tau_curve, "selfsim_val_real": ssv, "chosen_tau": best_tau,
                                   "diag_tau1": {"bits": diag_bits, "mean_pi_raw": diag_pi, "selfsim_test_sampled": ssd, "copy_rate": round(stats(dpl, ())[0], 4),
                                                 "joint_choices_sampled": {"gen": int(dc[0]), **{str(L): int(dc[j + 1]) for j, L in enumerate(LAGS)}}}}
    cg, ssg = stats(gplans, (1, 2, 4, 8, 16)); cm, ssm = stats([sample_markov() for _ in range(n_plans)])
    for pl in gplans:
        assert pl.dtype.kind == "i" and pl.shape == (32, R)
    arr2_gap = {4: 0.0834, 8: 0.0459}
    gap = {l: abs(ssg[l] - sst[l]) for l in (4, 8)}
    res["T3"] = {"copy_rate_gru": round(cg, 4), "copy_rate_markov": round(cm, 4), "selfsim_test": sst, "selfsim_gru": ssg, "selfsim_markov": ssm,
                 "met": bool(cg <= 0.05 and all(abs(ssg[l] - sst[l]) < abs(ssm[l] - sst[l]) for l in (4, 8))),
                 "joint_choices_sampled": njoint}
    ref_t, ref_o = (3.2747, 2.9245) if variant == 3 else (3.0859, 2.6520)  # ARR-4: within 2% of ARR-3
    pk = "ARR3_primary" if variant == 3 else "ARR4_primary"
    res[pk] = {
        "c1_test_bits": res["test"]["gru_bits"], "c1_test_max": round(ref_t * 1.02, 4), "c1_ood_bits": res["ood"]["gru_bits"], "c1_ood_max": round(ref_o * 1.02, 4),
        "c1_met": bool(res["test"]["gru_bits"] <= ref_t * 1.02 and res["ood"]["gru_bits"] <= ref_o * 1.02),
        "c2_gap": {str(l): round(gap[l], 4) for l in (4, 8)}, "c2_gap_arr2": {str(l): arr2_gap[l] for l in (4, 8)},
        "c2_reduction": {str(l): round(1 - gap[l] / arr2_gap[l], 4) for l in (4, 8)},
        "c2_met": bool(all(gap[l] <= 0.5 * arr2_gap[l] for l in (4, 8))),
        "c3_copy_rate": round(cg, 4), "c3_met": bool(cg <= 0.05)}
    res[pk]["all_met"] = bool(res[pk]["c1_met"] and res[pk]["c2_met"] and res[pk]["c3_met"])
    if samp_seeds:  # ARR-4R: repeated test sampling with independent seeds (after everything else; uses own rngs)
        lags16 = list(range(1, 17)); _, sst16 = stats(test32, lags16); runs = []
        for ss_ in samp_seeds:
            gs = torch.Generator(device=dev); gs.manual_seed(ss_); pls, cc = sample_batch(n_plans, gs, frng=np.random.default_rng(ss_))
            cpr, ssr = stats(pls, lags16)
            runs.append({"samp_seed": ss_, "copy_rate": round(cpr, 5), "selfsim": ssr, "gap": {str(l): ssr[l] - sst16[l] for l in lags16},
                         "joint_choices": {"gen": int(cc[0]), **{str(L): int(cc[j + 1]) for j, L in enumerate(LAGS)}}})
            print("samp", ss_, "copy", round(cpr, 4), "lag4", round(ssr[4], 4), "lag8", round(ssr[8], 4), flush=True)
        res["ARR4R"] = {"train_seed": train_seed, "tau": net.tau, "selfsim_test_real": sst16, "runs": runs}
    res["seconds"] = round(time.time() - t00)
    torch.save(net.state_dict(), out / f"{tag}_gru.pt"); np.save(out / "rhythm_centers.npy", C)
    json.dump(res, open(out / f"{tag}.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    kw = {v.split("=")[0]: v.split("=")[1] for v in sys.argv[1:] if "=" in v}; a = [v for v in sys.argv[1:] if "=" not in v]
    var = int(kw.get("variant", 3)); assert var in (3, 4), var
    arch = {k: (float(kw[k]) if k == "lr" else (kw[k] if k in ("select", "tag") else int(kw[k]))) for k in ("E", "H", "NL", "cap", "lr", "deadline_s", "select", "resume", "tag") if k in kw} or None
    samp = [int(v) for v in kw["samp"].split(",")] if "samp" in kw else None
    ex = {k: kw[k] for k in ("centers", "eval_names") if k in kw}
    if "seeds" in kw:  # ARR-4R: several training seeds in one job, each into <out>/seed<N>
        for sd in [int(v) for v in kw["seeds"].split(",")]:
            run(a[0], str(Path(a[1]) / f"seed{sd}"), *(int(v) for v in a[2:5]), variant=var, train_seed=sd, samp_seeds=samp, arch=arch, **ex)
    else:
        run(a[0], a[1], *(int(v) for v in a[2:5]), variant=var, samp_seeds=samp, arch=arch, **ex)
