"""ART-1 preparation (research/genesis/art1-2026-12-18/PREREG-ART1-DRAFT.md; design: analysis-2026-12-18/ART-EVAL.md §3).

Paired stimuli for a blind pairwise listening test: ARR-6S vs ARR-4 (ARR-4R training seed 101) on the same ARR-1 test
songs, with the same fixed melody (role "air") and bass (role "ground") taken from the song, the same sampling seed, the
same realizer, the same synth, tempo, excerpt bars and loudness. Everything is local; nothing here uploads or publishes.

  python art1_prep.py select <arr1.npz> <pdmx_root> <out_dir> [n=8]          # stimuli.json (seeded, no listening)
  python art1_prep.py assign <out_dir>                                        # key.json (0400) + assignment.csv
  python art1_prep.py render <out_dir> <pdmx_root> [S=<ckpt>,<json>] [B=<ckpt>,<json>] [conds=O,R,X,S,B]
  python art1_prep.py verify <arr1.npz> <ckpt> <json> <centers.npy> [n=]         # checkpoint reproduces its test bits
  python art1_prep.py smoke  <out_dir> <pdmx_root> <ckpt>                     # code-path check only, never a stimulus

Conditions: O = original PDMX notes (all roles), R = original plan tokens of the free roles through the realizer
(oracle plan), X = R onsets with random chromatic pitches (catch control), S = ARR-6S, B = ARR-4R seed 101.
Fixed roles (ground, air) are the song's own notes in every condition; free roles: body, motion, drums.
Model checkpoints are NOT in the sandbox (PC: D:\\renat-models\\arr\\run6s\\seed101, run4r\\seed101); S and B render only
when their paths are given. CPU only, 2 threads."""
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "arr"))
from feats import ROLES, frames, read  # noqa: E402

LAGS = [1, 2, 4, 8, 16]
R = 5
FIXED = (0, 3)          # ground, air: the song's own notes
FREE = (1, 2, 4)        # body, motion, drums: generated
L_PLAN = 32             # plan length (as the T3 sampler)
EX0, EXN = 8, 10        # excerpt: bars 8..17 (8 bars of burn-in)
BPM = 96.0              # 10 bars = 25.0 s
SR = 32000
LUFS = -23.0
STIM_TAG = "ART-1 stimuli 2026-12-18"
SAMP_BASE = 7100        # sampling seed of song k = SAMP_BASE + k (same for S and B)


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- selection
def select(arr1, root, out, n=8):
    D = np.load(arr1); F, lens, split, names = D["F"], D["lens"], D["split"], D["names"]
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]); cand = []
    for i in np.where(split == "test")[0]:
        if lens[i] < L_PLAN:
            continue
        f = F[starts[i]:starts[i] + L_PLAN]; ex = f[EX0:EX0 + EXN]
        if (ex[:, 0, 0] > 0).mean() >= 0.8 and (ex[:, 3, 0] > 0).mean() >= 0.8 and os.path.exists(Path(root) / names[i]):
            cand.append(str(names[i]))
    cand.sort(); seed = int(sha(STIM_TAG.encode())[:8], 16); rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(cand), n, replace=False).tolist())
    songs = [{"k": k, "name": cand[j], "samp_seed": SAMP_BASE + k} for k, j in enumerate(pick)]
    res = {"tag": STIM_TAG, "rng_seed": seed, "rule": "ARR-1 test split, >=32 bars, ground and air active in >=80% of "
           f"bars {EX0}-{EX0 + EXN - 1}, MIDI present; candidates sorted by name; numpy default_rng(seed).choice(n, no replace)",
           "n_candidates": len(cand), "candidates_sha256": sha("\n".join(cand).encode()), "songs": songs,
           "excerpt_bars": [EX0, EX0 + EXN - 1], "bpm": BPM, "plan_len": L_PLAN, "fixed_roles": [ROLES[r] for r in FIXED],
           "free_roles": [ROLES[r] for r in FREE]}
    Path(out).mkdir(parents=True, exist_ok=True); json.dump(res, open(Path(out) / "stimuli.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "songs"}, indent=1)); print([s["name"][-14:] for s in songs])


# ---------------------------------------------------------------- blind assignment
def assign(out):
    out = Path(out); st = json.load(open(out / "stimuli.json")); kp = out / "key.json"
    assert not kp.exists(), "key.json exists; never regenerate a sealed key"
    salt = secrets.token_hex(32)
    cid = lambda song, cond: sha(f"{salt}|clip|{song}|{cond}".encode())[:12]  # noqa: E731
    trials = []
    for s in st["songs"]:
        for a, b in (("S", "B"), ("S", "O"), ("B", "O")):
            trials.append({"kind": "main", "song": s["k"], "pair": a + b, "x": a, "y": b})
    ks = [s["k"] for s in st["songs"]]; r = np.random.default_rng(int(sha(f"{salt}|catch".encode())[:8], 16))
    c = r.choice(ks, 4, replace=False).tolist()
    trials += [{"kind": "catch_same", "song": int(c[0]), "pair": "OO", "x": "O", "y": "O"},
               {"kind": "catch_same", "song": int(c[1]), "pair": "SS", "x": "S", "y": "S"},
               {"kind": "catch_rand", "song": int(c[2]), "pair": "XO", "x": "X", "y": "O"},
               {"kind": "catch_rand", "song": int(c[3]), "pair": "XR", "x": "X", "y": "R"}]
    for t in trials:
        tid = f"{t['kind']}|{t['song']}|{t['pair']}"
        swap = int(sha(f"{salt}|side|{tid}".encode())[:2], 16) & 1
        t["A"], t["B"] = (t["y"], t["x"]) if swap else (t["x"], t["y"])
        t["order_key"] = sha(f"{salt}|order|{tid}".encode())
    trials.sort(key=lambda t: t["order_key"])
    rows = []
    for i, t in enumerate(trials, 1):
        t["trial"] = i; t["clip_A"] = cid(t["song"], t["A"]); t["clip_B"] = cid(t["song"], t["B"])
        if t["A"] == t["B"]:
            t["clip_B"] = t["clip_A"]
        rows.append(f"{i},{t['clip_A']},{t['clip_B']}"); del t["order_key"]
    clips = {cid(s, c): {"song": s, "cond": c} for s in ks for c in ("O", "R", "X", "S", "B")}
    key = {"salt": salt, "trials": trials, "clips": clips, "note": "sealed: do not open before all listening is done"}
    kp.write_text(json.dumps(key, indent=1)); os.chmod(kp, 0o400)
    (out / "assignment.csv").write_text("trial,clip_A,clip_B\n" + "\n".join(rows) + "\n")
    print("key sha256", sha(kp.read_bytes())); print("assignment.csv sha256", sha((out / "assignment.csv").read_bytes()))
    print("trials", len(trials), "main", sum(t["kind"] == "main" for t in trials))


# ---------------------------------------------------------------- notes, roles, plans
def role_notes(path, max_bars=128):
    """notes per role (onset_q, offset_q, pitch), with exactly feats.frames' role grouping."""
    notes, _, _, _ = read(path)
    tracks = [(k, v) for k, v in notes.items() if len(v) >= 8]
    drums = [v for k, v in tracks if k[1] == 9]; pitched = [(np.median([p for _, _, p in v]), v) for k, v in tracks if k[1] != 9]
    pitched.sort(key=lambda x: x[0]); n = len(pitched); groups = {r: [] for r in ROLES}
    if n <= 4:
        nm = {2: ["ground", "air"], 3: ["ground", "body", "air"], 4: ["ground", "body", "motion", "air"]}[n]
        for (_, v), r in zip(pitched, nm):
            groups[r] += v
    else:
        qs = np.quantile([mp for mp, _ in pitched], [0.25, 0.5, 0.75])
        for mp, v in pitched:
            groups[ROLES[int(np.digitize(mp, qs))]] += v
    for v in drums:
        groups["drums"] += v
    return groups


def plan_tokens(path, centers):
    F, M = frames(path)
    bits = ((M[..., None] >> np.arange(16)) & 1).astype(np.float32)
    rc = ((bits[..., None, :] - centers[None, None]) ** 2).sum(-1).argmin(-1)
    tok = 1 + (((F[..., 1] * 3 + F[..., 2]) * 7 + F[..., 3]) * 32 + rc)
    return np.where(F[..., 0] > 0, tok, 0).astype(np.int64)


def decode(tok):
    t = int(tok) - 1; rc = t % 32; t //= 32; reg = t % 7; t //= 7; poly = t % 3; dens = t // 3
    return dens, poly, reg, rc


def realize(tokens, groups, centers, rand_pitch=False, song_key=""):
    """plan [L,5] + the song's fixed-role notes -> note list (role, onset_q, offset_q, pitch, vel). Deterministic: the
    notes of a free role in a bar depend only on (song, role, bar, token, fixed-role pitches), so equal tokens give
    equal notes in every condition."""
    out = []
    for r in FIXED:
        out += [(r, s, e, p, 0.8) for s, e, p in groups[ROLES[r]] if s < 4 * len(tokens)]
    fx = [(s, e, p) for r in FIXED for s, e, p in groups[ROLES[r]]]; pool_prev = [0, 4, 7]
    for b in range(len(tokens)):
        pcs = sorted({p % 12 for s, e, p in fx if s < 4 * b + 4 and e > 4 * b})
        pool = pcs if pcs else pool_prev
        if len(pool) == 1:
            pool = sorted({pool[0], (pool[0] + 7) % 12})
        pool_prev = pool
        for r in FREE:
            tok = tokens[b, r]
            if tok <= 0:
                continue
            dens, poly, reg, rc = decode(tok); npc = (1, 2, 3)[poly]; cnt = (0, 2, 4, 8, 12)[dens]
            nst = int(np.clip(round(cnt / npc), 1, 16)); c = centers[rc]
            steps = sorted(np.argsort(-c + np.arange(16) * 1e-6, kind="stable")[:nst].tolist())
            rng = np.random.default_rng(int(sha(f"{song_key}|{r}|{b}|{int(tok)}|{pool}|{int(rand_pitch)}".encode())[:8], 16))
            for j, st in enumerate(steps):
                on = 4 * b + st / 4; off = 4 * b + (steps[j + 1] if j + 1 < len(steps) else 16) / 4
                if dens == 0:
                    on, off = 4 * b, 4 * b + 4
                if r == 4:  # drums: kick / snare / hat by step
                    out.append((4, on, on + 0.25, 36 if st % 8 == 0 else 38 if st % 8 == 4 else 42, 0.7)); continue
                tgt = 24 + 12 * reg + 6
                if rand_pitch:
                    ps = rng.integers(tgt - 12, tgt + 12, npc).tolist()
                else:
                    cands = [p for p in range(tgt - 9, tgt + 10) if p % 12 in pool]
                    cands.sort(key=lambda p: (abs(p - tgt), p)); top = cands[:max(npc + 2, 3)]
                    ps = sorted(rng.choice(top, min(npc, len(top)), replace=False).tolist())
                for p in ps:
                    out.append((r, on, max(off, on + 0.25), int(p), 0.55 if r == 1 else 0.6))
    return out


# ---------------------------------------------------------------- model (copy of scripts/pc/arr_train.py Net)
def load_net(ckpt, js):
    import torch
    torch.set_num_threads(2)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True); meta = json.load(open(js))
    V, E = sd["emb.weight"].shape; H = sd["proj.weight"].shape[1]; NL = sum(k.startswith("gru.weight_ih_l") for k in sd)

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.emb = torch.nn.Embedding(V, E); s.gru = torch.nn.GRU(R * E + 4 + len(LAGS), H, num_layers=NL, batch_first=True, dropout=0.1 if NL > 1 else 0.0); s.proj = torch.nn.Linear(H, R * E)
            s.bias = torch.nn.Parameter(torch.zeros(R, V)); s.gate = torch.nn.Linear(H, R * (len(LAGS) + 1)); s.joint = torch.nn.Linear(H, 1 + len(LAGS)); s.tau = 1.0

        def rep_feats(s, x):
            fs = []
            for Lg in LAGS:
                k = min(Lg, x.shape[1]); prev = torch.cat([torch.full_like(x[:, :k], -1), x[:, :x.shape[1] - k]], 1)
                fs.append((prev == x).all(-1).float())
            return torch.stack(fs, -1)

        def core(s, x, p):
            e = s.emb(x).flatten(2); h, _ = s.gru(torch.cat([e, p, s.rep_feats(x)], -1)); q = s.proj(h).view(*x.shape[:2], R, E)
            lg = q @ s.emb.weight.T + s.bias; jl = s.joint(h)
            inval = torch.stack([~(torch.arange(x.shape[1])[None, :] >= Lg - 1).expand(x.shape[0], -1) for Lg in LAGS], -1)
            jl = torch.cat([jl[..., :1], jl[..., 1:].masked_fill(inval, -1e9)], -1)
            if s.tau != 1.0:
                jl = jl / s.tau
            return h, lg, jl.log_softmax(-1)

    net = Net(); net.load_state_dict(sd, strict=True); net.eval()
    tau = (meta.get("ARR4R") or {}).get("tau") or (meta.get("ARR4_calibration") or {}).get("chosen_tau") or 1.0
    net.tau = float(tau)
    return net, {"V": int(V), "E": int(E), "H": int(H), "NL": int(NL), "tau": net.tau, "params": int(sum(p.numel() for p in net.parameters())),
                 "ckpt_sha256": sha(open(ckpt, "rb").read()), "json_test_bits": (meta.get("test") or {}).get("gru_bits")}


def pos_feats(n):
    b = np.arange(n); return np.stack([b % 4 / 3, b % 8 / 7, b % 16 / 15, b / max(1, n - 1)], 1).astype(np.float32)


def sample_conditional(net, fixed_plan, seed):
    """Exact conditional sampling of the free roles given the fixed roles, under the ARR-4 generative story:
    z ~ pi_tau(.|history) reweighted by p(fixed roles of bar t | z); z = repeat L -> bar t-L (all roles; the fixed roles
    must match), z = generate -> each free role from its per-role mixture. Bar 0: free roles inactive."""
    import torch
    g = torch.Generator(); g.manual_seed(int(seed)); L = len(fixed_plan)
    xs = torch.zeros((1, L, R), dtype=torch.long); fp = torch.tensor(fixed_plan, dtype=torch.long)
    for r in FIXED:
        xs[0, :, r] = fp[:, r]
    pp = torch.tensor(pos_feats(L)[None]); zc = np.zeros(1 + len(LAGS), int)
    with torch.no_grad():
        for t in range(1, L):
            x = xs[:, :t]; h, lg, lpi = net.core(x, pp[:, 1:t + 1])
            gates = net.gate(h[:, -1]).view(1, R, len(LAGS) + 1).softmax(-1); mix = gates[..., :1] * lg[:, -1].softmax(-1)
            for j, Lg in enumerate(LAGS):
                if t >= Lg:
                    mix = mix.scatter_add(-1, xs[:, t - Lg][..., None], gates[..., j + 1:j + 2])
            lmix = (mix + 1e-6).log()[0]                                   # [R, V]
            lw = lpi[0, -1].clone(); lw[0] = lw[0] + sum(lmix[r, fp[t, r]] for r in FIXED)
            for j, Lg in enumerate(LAGS):
                ok = t >= Lg and all(int(xs[0, t - Lg, r]) == int(fp[t, r]) for r in FIXED)
                if not ok:
                    lw[j + 1] = -1e9
            z = int(torch.multinomial(lw.softmax(-1), 1, generator=g)); zc[z] += 1
            if z > 0:
                for r in FREE:
                    xs[0, t, r] = xs[0, t - LAGS[z - 1], r]
            else:
                for r in FREE:
                    xs[0, t, r] = int(torch.multinomial((mix[0, r] + 1e-6), 1, generator=g))
    return xs[0].numpy(), zc.tolist()


def verify(arr1, ckpt, js, centers, n=0):
    """test bits of the checkpoint on ARR-1's test songs must equal its json (same scoring as arr_train.gru_bits)."""
    import torch
    net, info = load_net(ckpt, js); C = np.load(centers); D = np.load(arr1)
    F, M, lens, split = D["F"], D["M"], D["lens"], D["split"]; starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    bits = ((M[..., None] >> np.arange(16)) & 1).astype(np.float32); T = np.zeros(F.shape[:2], np.int64)
    for i in range(0, len(F), 20000):
        rc = ((bits[i:i + 20000][..., None, :] - C[None, None]) ** 2).sum(-1).argmin(-1)
        T[i:i + 20000] = np.where(F[i:i + 20000, :, 0] > 0, 1 + (((F[i:i + 20000, :, 1] * 3 + F[i:i + 20000, :, 2]) * 7 + F[i:i + 20000, :, 3]) * 32 + rc), 0)
    sl = [T[starts[i]:starts[i] + lens[i]] for i in np.where(split == "test")[0]]; sl = sl[:n] if n else sl; tb = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(sl), 128):
            ch = sl[i:i + 128]; Lm = max(len(c) for c in ch); x = np.zeros((len(ch), Lm, R), np.int64); m = np.zeros((len(ch), Lm), np.float32); p = np.zeros((len(ch), Lm, 4), np.float32)
            for k, c in enumerate(ch):
                x[k, :len(c)] = c; m[k, :len(c)] = 1; p[k, :len(c)] = pos_feats(len(c))
            x, m, p = torch.tensor(x), torch.tensor(m), torch.tensor(p); pin = torch.cat([p[:, 1:], p[:, -1:]], 1)
            xi, tg, pi_ = x[:, :-1], x[:, 1:], pin[:, :-1]; h, lg, lpi = net.core(xi, pi_)
            gates = net.gate(h).view(*xi.shape[:2], R, len(LAGS) + 1).softmax(-1)
            mix = gates[..., 0] * lg.log_softmax(-1).gather(-1, tg[..., None])[..., 0].exp(); eqs = []
            for j, Lg in enumerate(LAGS):
                k = min(Lg - 1, xi.shape[1]); src = torch.cat([torch.zeros_like(xi[:, :k]), xi[:, :xi.shape[1] - k]], 1) if Lg > 1 else xi
                vm = (torch.arange(xi.shape[1])[None, :] >= Lg - 1); mix = mix + gates[..., j + 1] * vm[..., None].float() * (src == tg).float()
                eqs.append((src == tg).all(-1) & vm)
            lpg = (mix + 1e-6).log().sum(-1); eq = torch.stack(eqs, -1).float()
            comps = torch.cat([lpi[..., :1] + lpg[..., None], lpi[..., 1:] + eq.clamp_min(1e-12).log()], -1)
            lpb = torch.logsumexp(comps, -1); mm = m[:, 1:]
            tb -= (lpb * mm).sum().item() / np.log(2); n += mm.sum().item() * R
    got = tb / n; print(json.dumps({**info, "test_bits_recomputed": round(got, 4), "match": bool(abs(got - (info["json_test_bits"] or 0)) < 5e-4)}))


# ---------------------------------------------------------------- synth and loudness
def synth(notes, t0q, nbars):
    spq = 60.0 / BPM; dur = nbars * 4 * spq; n = int((dur + 1.5) * SR); y = np.zeros(n, np.float64); rng = np.random.default_rng(0)
    gain = {0: 0.55, 1: 0.28, 2: 0.30, 3: 0.45, 4: 0.40}
    for r, on, off, p, v in notes:
        if off <= t0q or on >= t0q + 4 * nbars:
            continue
        s = max(on, t0q) - t0q; e = min(off, t0q + 4 * nbars) - t0q; i0 = int(s * spq * SR)
        if r == 4:
            ln = int(0.25 * SR); t = np.arange(ln) / SR
            if p == 36:
                w = np.sin(2 * np.pi * (50 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
            elif p == 38:
                w = (np.random.default_rng(int(i0)).standard_normal(ln) * 0.6 + np.sin(2 * np.pi * 190 * t) * 0.4) * np.exp(-t * 22)
            else:
                nz = np.random.default_rng(int(i0) + 1).standard_normal(ln); w = np.diff(nz, prepend=0) * np.exp(-t * 60) * 0.5
        else:
            ln = int(max(e - s, 0.1) * spq * SR) + int(0.08 * SR); t = np.arange(ln) / SR; f = 440 * 2 ** ((p - 69) / 12)
            if r == 0:
                w = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t); env = np.minimum(t / 0.01, 1) * np.exp(-t * 1.5)
            elif r == 1:
                w = sum(np.sin(2 * np.pi * f * k * t) / k ** 2 for k in (1, 3, 5)); env = np.minimum(t / 0.06, 1)
            elif r == 2:
                w = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4)); env = np.exp(-t * 6)
            else:
                w = sum(np.sin(2 * np.pi * f * k * t) * a for k, a in ((1, 1), (2, 0.4), (3, 0.25), (4, 0.1))); env = np.minimum(t / 0.02, 1) * np.exp(-t * 0.8)
            rel = np.clip((ln - np.arange(ln)) / (0.08 * SR), 0, 1); w = w * env * rel
        w = w * gain[r] * v; j1 = min(n, i0 + len(w)); y[i0:j1] += w[:j1 - i0]
    return y


def lufs_ffmpeg(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=framelog=quiet", "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr); return float(m[-1])


def write_wav(path, y):
    import soundfile as sf
    sf.write(str(path), y.astype(np.float32), SR, subtype="PCM_16")


def norm_write(path, y):
    y = y / max(np.abs(y).max(), 1e-9) * 0.5; write_wav(path, y); lu = lufs_ffmpeg(path); g = 10 ** ((LUFS - lu) / 20); y2 = y * g
    pk = float(np.abs(y2).max()); assert pk < 0.99, (path, "would clip", pk)
    write_wav(path, y2); return {"lufs_pre": lu, "gain_db": round(20 * np.log10(g), 2), "peak": round(pk, 3), "lufs": lufs_ffmpeg(path)}


# ---------------------------------------------------------------- symbolic metrics (observation only)
def sym_metrics(notes, t0q, nbars, roles=FREE):
    ns = [(r, on, off, p) for r, on, off, p, _ in notes if r in roles and t0q <= on < t0q + 4 * nbars]
    pit = [n for n in ns if n[0] != 4]; res = {"n_notes": len(ns)}

    def ent(ps):
        if not ps:
            return None
        h = np.bincount([p % 12 for p in ps], minlength=12) / len(ps); h = h[h > 0]; return float(-(h * np.log2(h)).sum())
    e1 = [ent([p for _, on, _, p in pit if t0q + 4 * b <= on < t0q + 4 * b + 4]) for b in range(nbars)]
    e4 = [ent([p for _, on, _, p in pit if t0q + 4 * b <= on < t0q + 4 * b + 16]) for b in range(0, nbars - 3, 4)]
    res["pc_entropy_1bar"] = float(np.mean([e for e in e1 if e is not None])) if any(e is not None for e in e1) else None
    res["pc_entropy_4bar"] = float(np.mean([e for e in e4 if e is not None])) if any(e is not None for e in e4) else None
    if pit:
        h = np.bincount([p % 12 for _, _, _, p in pit], minlength=12); maj = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], bool)
        res["scale_consistency"] = float(max(h[np.roll(maj, k)].sum() for k in range(12)) / h.sum())
    beats = np.zeros(nbars * 4, bool)
    for _, on, off, _ in ns:
        beats[int(on - t0q):int(np.ceil(min(off, t0q + 4 * nbars) - t0q))] = True
    res["empty_beat_rate"] = float(1 - beats.mean())
    on_steps = {}
    for _, on, _, _ in pit:
        on_steps[round(on * 4)] = on_steps.get(round(on * 4), 0) + 1
    res["polyphony"] = float(np.mean(list(on_steps.values()))) if on_steps else None
    gm = np.zeros((nbars, 16), bool)
    for _, on, _, _ in ns:
        q = int(round((on - t0q) * 4)); gm[min(q // 16, nbars - 1), q % 16] = True
    gs = [1 - np.logical_xor(gm[i], gm[j]).sum() / 16 for i in range(nbars) for j in range(i + 1, nbars)]
    res["groove_similarity"] = float(np.mean(gs))
    return res


def plan_selfsim(plan, roles=FREE, lags=(4, 8)):
    p = plan[:, list(roles)]; return {str(L): float(np.mean([(p[t] == p[t - L]).all() for t in range(L, len(p))])) for L in lags}


# ---------------------------------------------------------------- render
def render(out, root, conds=("O", "R", "X"), models=None, subdir="clips", final=True):
    out = Path(out); st = json.load(open(out / "stimuli.json")); C = np.load(Path(__file__).resolve().parents[2] / "var/arr/run1/rhythm_centers.npy")
    key = json.load(open(out / "key.json")) if (out / "key.json").exists() and final else None
    cid = {(v["song"], v["cond"]): k for k, v in key["clips"].items()} if key else {}
    nets = {c: load_net(*models[c].split(",")) for c in (models or {})}
    d = out / subdir; d.mkdir(parents=True, exist_ok=True); man = {"clips": {}, "models": {c: v[1] for c, v in nets.items()}}
    t0q = 4 * EX0
    for s in st["songs"]:
        path = str(Path(root) / s["name"]); groups = role_notes(path); tok = plan_tokens(path, C)[:L_PLAN]; sk = s["name"]
        for c in conds:
            if c in ("S", "B") and c not in nets:
                continue
            info = {}
            if c == "O":
                notes = [(ROLES.index(r), on, off, p, 0.8 if ROLES.index(r) in FIXED else 0.6) for r in ROLES for on, off, p in groups[r]]; plan = tok
            elif c in ("R", "X"):
                plan = tok; notes = realize(plan, groups, C, rand_pitch=(c == "X"), song_key=sk)
            else:
                plan, zc = sample_conditional(nets[c][0], tok, s["samp_seed"]); notes = realize(plan, groups, C, song_key=sk); info["joint_choices"] = zc
            name = cid.get((s["k"], c), f"song{s['k']}_{c}") if final else f"song{s['k']}_{c}"
            y = synth(notes, t0q, EXN); wav = d / f"{name}.wav"; info.update(norm_write(wav, y))
            info.update({"song": s["k"], "cond": c, "wav_sha256": sha(wav.read_bytes()), "plan_free_sha256": sha(plan[:, list(FREE)].tobytes()),
                         "sym_free": sym_metrics(notes, t0q, EXN), "plan_selfsim_free": plan_selfsim(plan)})
            man["clips"][name] = info; print(name, c, s["k"], info["lufs"], info["sym_free"].get("n_notes"), flush=True)
    mp = out / f"manifest-{subdir}-{''.join(conds)}.json"  # names song/condition -> sealed like the key (0400)
    assert not mp.exists(), mp
    mp.write_text(json.dumps(man, indent=1)); os.chmod(mp, 0o400); print("manifest", mp, sha(mp.read_bytes()))


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if "=" not in v]; kw = dict(v.split("=", 1) for v in sys.argv[1:] if "=" in v); cmd = a[0]
    if cmd == "select":
        select(a[1], a[2], a[3], int(kw.get("n", 8)))
    elif cmd == "assign":
        assign(a[1])
    elif cmd == "render":
        models = {c: kw[c] for c in ("S", "B") if c in kw}
        render(a[1], a[2], tuple(kw.get("conds", "O,R,X,S,B").split(",")), models)
    elif cmd == "verify":
        verify(a[1], a[2], a[3], a[4], int(kw.get("n", 0)))
    elif cmd == "smoke":
        tmpj = Path(a[1]) / "smoke_meta.json"; tmpj.parent.mkdir(parents=True, exist_ok=True); tmpj.write_text("{}")
        render(a[1], a[2], ("S",), {"S": f"{a[3]},{tmpj}"}, subdir="smoke", final=False)
