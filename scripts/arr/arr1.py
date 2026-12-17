"""ARR-1 (research/genesis/arr-2026-12-17/PREREG-ARR1.md).
  build: python arr1.py build <PDMX.csv> <pdmx_root> <out.npz>
  run:   python arr1.py run <data.npz> <out_dir>"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats  # noqa: E402

import os
COPY = os.environ.get("ARR_COPY") == "1"   # ARR-2
LAGS = [1, 2, 4, 8, 16]
HOLD_GENRE = "folk"  # largest genre outside the top 2 (classical, NA), fixed in the prereg before training
MAXN = 24000


def split_of(path):
    h = int(hashlib.sha1(path.encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


def _one(args):
    p, root = args
    try:
        r = feats.frames(str(Path(root) / p))
    except Exception:  # noqa: BLE001
        return None
    return r


def build(csv_path, root, out):
    from multiprocessing import Pool
    csv.field_size_limit(10 ** 9); rows = []
    for row in csv.DictReader(open(csv_path, newline="")):
        if row["license_conflict"] == "False" and row["mid"] != "NA" and row["n_tracks"] not in ("NA", "") and int(float(row["n_tracks"])) >= 2 and float(row["song_length.bars"] or 0) >= 16:
            rows.append((row["mid"], row["genres"].split("-")[0]))
    hold = [r for r in rows if r[0] and r[1] == HOLD_GENRE]; rest = [r for r in rows if r[1] != HOLD_GENRE]
    rest.sort(key=lambda r: hashlib.sha1(r[0].encode()).hexdigest()); rest = rest[:MAXN]
    todo = [(r[0], "ood") for r in hold] + [(r[0], split_of(r[0])) for r in rest]
    t0 = time.time(); F = []; Mk = []; S = []; names = []
    with Pool(2) as pool:
        for k, res in enumerate(pool.imap(_one, [(p, root) for p, _ in todo], chunksize=32)):
            if res is not None:
                F.append(res[0]); Mk.append(res[1]); S.append(todo[k][1]); names.append(todo[k][0])
            if k % 2000 == 0:
                print(k, len(F), round(time.time() - t0), flush=True)
    lens = np.array([len(f) for f in F]); np.savez_compressed(out, F=np.concatenate(F), M=np.concatenate(Mk), lens=lens, split=np.array(S), names=np.array(names))
    print("kept", len(F), "of", len(todo), {s: int((np.array(S) == s).sum()) for s in ("train", "val", "test", "ood")})


def tokens(F, M, centers):
    """F [N,5,5], M [N,5] -> tokens [N,5] (0 = inactive)."""
    bits = ((M[..., None] >> np.arange(16)) & 1).astype(np.float32)          # [N,5,16]
    d = ((bits[..., None, :] - centers[None, None]) ** 2).sum(-1); rc = d.argmin(-1)  # [N,5]
    tok = 1 + (((F[..., 1] * 3 + F[..., 2]) * 7 + F[..., 3]) * 32 + rc)       # density5 x poly3 x reg7 x rhythm32
    return np.where(F[..., 0] > 0, tok, 0)


def run(data, out_dir):
    import torch
    torch.set_num_threads(2); rng = np.random.default_rng(0); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    D = np.load(data); F, M, lens, split = D["F"], D["M"], D["lens"], D["split"]; starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    songs = {s: [(starts[i], lens[i]) for i in np.where(split == s)[0]] for s in ("train", "val", "test", "ood")}
    tr_rows = np.concatenate([np.arange(a, a + l) for a, l in songs["train"]]); act = F[tr_rows][..., 0] > 0
    B = ((M[tr_rows][act][:, None] >> np.arange(16)) & 1).astype(np.float32); B = B[rng.choice(len(B), min(200000, len(B)), replace=False)]
    C = B[rng.choice(len(B), 32, replace=False)].copy()
    for _ in range(25):  # k-means, train split only
        a = ((B[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(32):
            if (a == k).any():
                C[k] = B[a == k].mean(0)
    T = tokens(F, M, C); V = int(T.max()) + 1; print("vocab", V, flush=True)
    seqs = {s: [T[a:a + l] for a, l in v] for s, v in songs.items()}

    def pos_feats(l):
        b = np.arange(l); return np.stack([b % 4 / 3, b % 8 / 7, b % 16 / 15, b / max(1, l - 1)], 1).astype(np.float32)

    # ---- baselines (fit on train) ----
    R = 5; uni = np.ones((R, V)); same = np.zeros(R); tot = np.zeros(R); bi = [dict() for _ in range(R)]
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

    # ---- GRU ----
    class Net(torch.nn.Module):
        # output head tied to the input embedding (per-role projection H -> E, then E x V shared): keeps <= 1.5 M params
        def __init__(s, V, E=48, H=192):
            super().__init__(); s.emb = torch.nn.Embedding(V, E); s.gru = torch.nn.GRU(R * E + 4, H, batch_first=True); s.proj = torch.nn.Linear(H, R * E)
            s.bias = torch.nn.Parameter(torch.zeros(R, V)); s.V = V; s.E = E
            if COPY:
                s.gate = torch.nn.Linear(H, R * (len(LAGS) + 1))

        def forward(s, x, p):
            e = s.emb(x).flatten(2); h, _ = s.gru(torch.cat([e, p], -1)); q = s.proj(h).view(*x.shape[:2], R, s.E)
            lg = q @ s.emb.weight.T + s.bias
            if not COPY:
                return lg
            return s.mixture(x, h, lg, None)

        def mixture(s, x, h, lg, tgt):
            """ARR-2 pointer/copy: gated mixture of the generator and the same role's token 1,2,4,8,16 bars back.
            tgt None -> full log-distribution (sampling); tgt given -> log p(tgt) only (cheap training/eval)."""
            gates = s.gate(h).view(*x.shape[:2], R, len(LAGS) + 1).softmax(-1)
            if tgt is None:
                mix = gates[..., :1] * lg.softmax(-1)
            else:
                mix = gates[..., 0] * lg.log_softmax(-1).gather(-1, tgt[..., None])[..., 0].exp()
            for j, L in enumerate(LAGS):
                T_ = x.shape[1]; k = min(L - 1, T_)
                src = torch.cat([torch.zeros_like(x[:, :k]), x[:, :T_ - k]], 1) if L > 1 else x
                valid = (torch.arange(x.shape[1])[None, :, None] >= L - 1).float()
                g = gates[..., j + 1] * valid
                mix = mix.scatter_add(-1, src[..., None], g[..., None]) if tgt is None else mix + g * (src == tgt).float()
            return (mix + 1e-6).log()

        def logp_target(s, x, p, tgt):
            e = s.emb(x).flatten(2); h, _ = s.gru(torch.cat([e, p], -1)); q = s.proj(h).view(*x.shape[:2], R, s.E)
            lg = q @ s.emb.weight.T + s.bias
            return s.mixture(x, h, lg, tgt) if COPY else lg.log_softmax(-1).gather(-1, tgt[..., None])[..., 0]
    net = Net(V); npar = sum(p.numel() for p in net.parameters()); print("params", npar, flush=True); assert npar <= 1_500_000, npar
    opt = torch.optim.Adam(net.parameters(), 2e-3)

    def batches(sl, bs=64, shuffle=True):
        idx = rng.permutation(len(sl)) if shuffle else np.arange(len(sl))
        for i in range(0, len(sl), bs):
            ch = [sl[j] for j in idx[i:i + bs]]; L = max(len(c) for c in ch); x = np.zeros((len(ch), L, R), np.int64); m = np.zeros((len(ch), L), np.float32); p = np.zeros((len(ch), L, 4), np.float32)
            for k, c in enumerate(ch):
                x[k, :len(c)] = c; m[k, :len(c)] = 1; p[k, :len(c)] = pos_feats(len(c))
            yield torch.tensor(x), torch.tensor(m), torch.tensor(p)

    def gru_bits(sl):
        net.eval(); tb = 0.0; n = 0
        with torch.no_grad():
            for x, m, p in batches(sl, 128, False):
                pin = torch.cat([p[:, 1:], p[:, -1:]], 1)                  # position of the bar being predicted
                tgt = x[:, 1:]; lp = net.logp_target(x[:, :-1], pin[:, :-1], tgt); mm = m[:, 1:, None].expand_as(lp)
                tb -= (lp * mm).sum().item() / np.log(2); n += mm.sum().item()
        net.train(); return tb / n
    t0 = time.time()
    for ep in range(6):
        for x, m, p in batches(seqs["train"]):
            pin = torch.cat([p[:, 1:], p[:, -1:]], 1); lp = net.logp_target(x[:, :-1], pin[:, :-1], x[:, 1:]); mm = m[:, 1:, None].expand_as(lp); loss = -(lp * mm).sum() / mm.sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        print("epoch", ep, "val bits", round(gru_bits(seqs["val"]), 4), round(time.time() - t0), flush=True)
    res = {"params": int(npar), "vocab": V, "n_songs": {k: len(v) for k, v in seqs.items()}}
    for sname in ("test", "ood"):
        b = {nm: baseline_bits(nm, seqs[sname]) for nm in ("uni", "repeat", "markov")}; g = gru_bits(seqs[sname]); best = min(b.values())
        res[sname] = {"baselines_bits": {k: round(v, 4) for k, v in b.items()}, "gru_bits": round(g, 4), "gain_vs_best": round(1 - g / best, 4)}
    res["T1_met"] = res["test"]["gain_vs_best"] >= 0.05; res["T2_met"] = res["ood"]["gain_vs_best"] >= 0.03
    # ---- T3 ----
    train_win = set()
    for s in seqs["train"]:
        for t in range(len(s) - 7):
            train_win.add(s[t:t + 8].tobytes())

    def sample_gru(L=32):
        x = np.zeros((1, 1, R), np.int64); x[0, 0] = seqs["train"][rng.integers(len(seqs["train"]))][0]; out = [x[0, 0].copy()]
        with torch.no_grad():
            for t in range(1, L):
                p = torch.tensor(pos_feats(L)[1:t + 1][None]); lo = net(torch.tensor(np.array(out)[None]), p)[0, -1]
                nxt = torch.distributions.Categorical(logits=lo).sample().numpy(); out.append(nxt)
        return np.array(out)

    def sample_markov(L=32):
        s0 = seqs["train"][rng.integers(len(seqs["train"]))]; out = [s0[0].copy(), s0[1].copy()]
        for t in range(2, L):
            row = []
            for r in range(R):
                d2 = bi[r].get((out[-2][r], out[-1][r])); d1 = big1[r].get(out[-1][r])
                d = d2 or d1
                if d:
                    ks = list(d); w = np.array([d[k] for k in ks], float); row.append(ks[rng.choice(len(ks), p=w / w.sum())])
                else:
                    row.append(rng.choice(V, p=uni[r]))
            out.append(np.array(row))
        return np.array(out)

    def stats(plans):
        cp = np.mean([np.mean([pl[t:t + 8].tobytes() in train_win for t in range(len(pl) - 7)]) for pl in plans])
        ss = {lag: float(np.mean([np.mean([(pl[t] == pl[t - lag]).all() for t in range(lag, len(pl))]) for pl in plans])) for lag in (4, 8)}
        return float(cp), ss
    test32 = [s[:32] for s in seqs["test"] if len(s) >= 32]; _, sst = stats(test32)
    cg, ssg = stats([sample_gru() for _ in range(200)]); cm, ssm = stats([sample_markov() for _ in range(200)])
    res["T3"] = {"copy_rate_gru": round(cg, 4), "copy_rate_markov": round(cm, 4), "selfsim_test": sst, "selfsim_gru": ssg, "selfsim_markov": ssm,
                 "met": bool(cg <= 0.05 and all(abs(ssg[l] - sst[l]) < abs(ssm[l] - sst[l]) for l in (4, 8)))}
    torch.save(net.state_dict(), out / "arr1_gru.pt"); np.save(out / "rhythm_centers.npy", C)
    json.dump(res, open(out / "arr1.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    (build if sys.argv[1] == "build" else run)(*sys.argv[2:])
