"""E1 arms and searches (PREREG-E1 §2, §4).
A0: INV-4 proposer + own forward reranker (INV-8), depth 1.   A: A0 + grow (executed valid results become first-operand
parts, depth <= 3), proposer also trained on depth-2 rows.   B: S_B(d_cur|null, w) step synthesis, executed each step.
C: G(d_cur, w) -> subgoal d^, S_C(d_cur, d^) -> step; ExeDec-style beam (invalid and functional duplicates pruned).
noexec variants: same weights, intermediate state from the shared surrogate F, the budget spent on final candidates.
T1E: zero simulations to build K=10 complete programs (F for intermediate states), then each executed once to score."""
import json
import random
import time

import numpy as np
import torch

import e1_core as E
import e1_models as Mm
import inv4 as I4
from genesis import law_task

Fn = torch.nn.functional
BUDGET = 100
SAMPLES = 2000
CFG = {"beam": 4, "per_state": 6, "k_sub": 4, "eps": 0.25, "a_round": 20, "a_pool": 500, "bc_samples": 300}   # dev-tunable (§6.1)


def feat2(lawA, dA, lawB, dB, a, b, o, s):
    tmp = E.C.Parts([lawA, lawB], np.array([dA, dB])); return E.C.features(tmp, (0, a, 1, b, o, s))


# ---------------- A0 / A ----------------
class Rerank:
    """INV-8's own forward model, retrained on E1 data: features -> 18 category logits + validity."""

    def __init__(self, d_in):
        nn = torch.nn; self.trunk = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU()); self.cat = nn.Linear(256, 18); self.val = nn.Linear(256, 1)

    def params(self):
        return list(self.trunk.parameters()) + list(self.cat.parameters()) + list(self.val.parameters())

    def predict(self, X, want):
        with torch.no_grad():
            h = self.trunk(torch.tensor((np.asarray(X, np.float32) - self.mu) / self.sd)); lp = torch.log_softmax(self.cat(h).view(-1, 6, 3), -1)
            idx = torch.tensor([I4.VALS[k].index(want[k]) for k in E.KEYS]); pc = lp[:, torch.arange(6), idx].sum(1).exp().numpy(); pv = torch.sigmoid(self.val(h)[:, 0]).numpy()
        return pv, pc


def a_rows(lib, rows, depth_max):
    """(features, valid, cats or None, proposer target) for compositions up to depth_max."""
    P = lib.P; out = []
    for r in rows:
        st, ds, ks = r["s"], r["d"], r["k"]
        for t, step in enumerate(st):
            if t >= depth_max:
                break
            valid = t < len(ds)
            if t == 0:
                i, a, j, b, o, s = step; x = E.C.features(P, tuple(step)); tgt = ("p", 2 * i + a, 2 * j + b, 3 * o + s, None)
            else:
                a, k, b, o, s = step; L1 = E.build_chain(lib, [tuple(z) for z in st[:t]])[-1]
                x = feat2(L1, ds[t - 1], P.laws[k], P.desc[k], a, b, o, s); tgt = ("g", a, 2 * k + b, 3 * o + s, ds[t - 1])
            out.append((x, valid, dict(zip(E.KEYS, ks[t])) if valid else None, tgt))
    return out


def train_A(lib, rows, depth_max, seed, epochs=6, max_s=45 * 60):
    torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed); t0 = time.time()
    AR = a_rows(lib, rows, depth_max); X = np.array([x[0] for x in AR], np.float32); Vv = np.array([x[1] for x in AR], np.float32)
    rr = Rerank(X.shape[1]); rr.mu = X.mean(0); rr.sd = X.std(0) + 1e-6; Xt = torch.tensor((X - rr.mu) / rr.sd)
    vm = Vv.astype(bool); Yc = np.zeros((len(AR), 6), np.int64)
    for n, x in enumerate(AR):
        if x[2]:
            Yc[n] = [I4.VALS[k].index(x[2][k]) for k in E.KEYS]
    Yt = torch.tensor(Yc); Vt = torch.tensor(Vv)
    net = I4.make_net(lib.n); N = Mm.desc_norm(lib); D = torch.tensor(N(lib.P.desc))
    VR = [n for n, x in enumerate(AR) if x[1]]
    T = torch.tensor(np.stack([I4.cat_vec(AR[n][2]) for n in VR])); kind = torch.tensor([AR[n][3][0] == "g" for n in VR])
    f1 = torch.tensor([AR[n][3][1] for n in VR]); f2 = torch.tensor([AR[n][3][2] for n in VR]); f3 = torch.tensor([AR[n][3][3] for n in VR])
    gd = torch.tensor(np.stack([N(AR[n][3][4]) if AR[n][3][4] is not None else np.zeros(9, np.float32) for n in VR]))
    params = list(net.parameters()) + rr.params(); opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4)
    for ep in range(epochs):
        p = torch.tensor(rng.permutation(len(VR)))
        for k in range(0, len(p), 512):
            b = p[k:k + 512]; Ech = net.parts_emb(D); Ch = net.choice_emb(Ech); t = T[b]
            ext = net.pd(gd[b])[:, None, :] + net.side.weight[None]                     # the grown operand's (desc-only) 2 choices
            l1 = net.q1(t) @ Ch.T; l1e = (net.q1(t)[:, None, :] * ext).sum(-1); L1 = torch.cat([l1, l1e], 1)
            tgt1 = torch.where(kind[b], Ch.shape[0] + f1[b], f1[b]); lp = -Fn.cross_entropy(L1.masked_fill(~kind[b][:, None] & (torch.arange(L1.shape[1]) >= Ch.shape[0])[None], -1e9), tgt1, reduction="none")
            ei = torch.where(kind[b][:, None], ext[torch.arange(len(b)), f1[b].clamp(max=1)], Ch[f1[b].clamp(max=Ch.shape[0] - 1)])
            l2 = net.q2(torch.cat([t, ei, Ech.mean(0).expand_as(ei)], 1)) @ Ch.T; lp = lp - Fn.cross_entropy(l2, f2[b], reduction="none")
            ej = Ch[f2[b]]; l3 = net.h3(torch.cat([t, ei, ej, ei * ej, Ech.mean(0).expand_as(ei)], 1)); lp = lp - Fn.cross_entropy(l3, f3[b], reduction="none")
            bb = torch.tensor(rng.integers(0, len(AR), 512)); h = rr.trunk(Xt[bb]); m = Vt[bb]
            lc = (Fn.cross_entropy(rr.cat(h).view(-1, 6, 3).reshape(-1, 3), Yt[bb].reshape(-1), reduction="none").view(-1, 6).sum(1) * m).sum() / m.sum().clamp(min=1)
            loss = -lp.mean() + lc + Fn.binary_cross_entropy_with_logits(rr.val(h)[:, 0], m); opt.zero_grad(); loss.backward(); opt.step()
            if time.time() - t0 > max_s:
                break
        if time.time() - t0 > max_s:
            break
    net.eval(); return {"net": net, "rr": rr, "N": N, "D": D}, {"rows": len(AR), "train_s": round(time.time() - t0),
                                                                "params": sum(p.numel() for p in net.parameters()) + sum(p.numel() for p in rr.params())}


def a_propose(M, lib, want, grown, n, g):
    """Sample n compositions; first operand from parts or grown results (desc-only), second from parts."""
    net, D, N = M["net"], M["D"], M["N"]
    with torch.no_grad():
        t = torch.tensor(I4.cat_vec(want))[None]; E_ = net.parts_emb(D); Ch = net.choice_emb(E_)
        ext = (net.pd(torch.tensor(np.stack([N(x["d"]) for x in grown])))[:, None, :] + net.side.weight[None]).reshape(-1, Ch.shape[1]) if grown else Ch[:0]
        Ca = torch.cat([Ch, ext]); l1 = torch.log_softmax(net.q1(t) @ Ca.T, -1)[0]; ia = torch.multinomial(l1.exp(), n, replacement=True, generator=g)
        tt = t.expand(n, -1); ei = Ca[ia]; l2 = torch.log_softmax(net.q2(torch.cat([tt, ei, E_.mean(0).expand_as(ei)], 1)) @ Ch.T, -1)
        jb = torch.multinomial(l2.exp(), 1, generator=g)[:, 0]; ej = Ch[jb]; l3 = torch.log_softmax(net.h3(torch.cat([tt, ei, ej, ei * ej, E_.mean(0).expand_as(ei)], 1)), -1)
        os_ = torch.multinomial(l3.exp(), 1, generator=g)[:, 0]
    cnt = {}
    for a_, b_, c_ in zip(ia.tolist(), jb.tolist(), os_.tolist()):
        k = (a_ // 2, a_ % 2, b_ // 2, b_ % 2, c_ // 3, c_ % 3); cnt[k] = cnt.get(k, 0) + 1
    return [k for k, _ in sorted(cnt.items(), key=lambda x: -x[1])]


def arm_A(M, lib, want, rng, grow, budget=BUDGET, wall=None, Ftool=None, t1e_k=None):
    """grow=False: A0 (depth 1). Ftool given with t1e_k: T1E mode (0 sims to build, then k scoring sims)."""
    P = lib.P; g = torch.Generator().manual_seed(rng.randrange(1 << 30)); grown = []; tried = set(); sims = 0; best = 0.0; t0 = time.time()
    finals = []
    while True:
        if t1e_k is None and (sims >= budget and wall is None or wall is not None and time.time() - t0 > wall):
            break
        C_ = [c for c in a_propose(M, lib, want, grown if grow else [], SAMPLES, g) if c not in tried][:CFG["a_pool"]]
        if not C_:
            break
        X, laws, depths = [], [], []
        for c in C_:
            i, a, j, b, o, s = c
            if i < lib.n:
                L = E.C.compose(P, i, a, j, b, o, s); X.append(E.C.features(P, (i, a, j, b, o, s))); depths.append(1)
            else:
                gr = grown[i - lib.n]; L = E.compose_law(gr["law"], a, P.laws[j], b, o, s); X.append(feat2(gr["law"], gr["d"], P.laws[j], P.desc[j], a, b, o, s)); depths.append(gr["depth"] + 1)
            laws.append(L)
        pv, pc = M["rr"].predict(np.array(X, np.float32), want); order = np.argsort(-(pv * pc))
        if t1e_k is not None:  # T1E: grow with F's predicted results (no simulation), then choose the final K
            for k in order[: CFG["a_round"]]:
                c = C_[k]; tried.add(c); i = c[0]
                d1 = P.desc[i] if i < lib.n else grown[i - lib.n]["d"]
                pd, pvv = Ftool.predict(d1, [P.desc[c[2]]], [(c[1], c[3], c[4], c[5])])
                if grow and depths[k] < 3 and pvv[0] > 0.5:
                    grown.append({"law": laws[k], "d": pd[0], "depth": depths[k]})
                finals.append((float(pv[k] * pc[k]), laws[k]))
            if len(tried) >= 3 * CFG["a_round"] or not grow:
                break
            continue
        per = len(order) if not grow else CFG["a_round"]
        for k in order[:per]:
            if wall is None and sims >= budget or wall is not None and time.time() - t0 > wall:
                break
            c = C_[k]; tried.add(c); st, d = E.execute(laws[k]); sims += 1
            if d is not None:
                m = E.C.match(want, law_task.categories(d)); best = max(best, m)
                if m == 1.0:
                    return {"hit": True, "sims": sims, "depth": depths[k], "s": time.time() - t0}
                if grow and depths[k] < 3:
                    grown.append({"law": laws[k], "d": d, "depth": depths[k]})
        if not grow and wall is None:
            break
    if t1e_k is not None:
        finals.sort(key=lambda x: -x[0]); hit = False
        for _, L in finals[:t1e_k]:
            st, d = E.execute(L)
            if d is not None and E.C.match(want, law_task.categories(d)) == 1.0:
                hit = True
        return {"hit": hit, "sims": 0, "score_sims": min(t1e_k, len(finals)), "s": time.time() - t0}
    return {"hit": False, "sims": sims, "best": best, "s": time.time() - t0}


# ---------------- B / C ----------------
def chain_law(lib, base_law, step):
    P = lib.P
    if base_law is None:
        return E.C.compose(P, *step)
    a, k, b, o, s = step; return E.compose_law(base_law, a, P.laws[k], b, o, s)


def gen_steps(arm, models, lib, state, want, wvec, g, n_out, shuf_w=None, oracle=None):
    """Candidate next steps for one beam state, best first. arm 'B' or 'C'."""
    N = models["N"]; S = models["S"]; Ch = models["Ch"]
    cur = torch.tensor(N(state["d"]) if state["d"] is not None else np.zeros(9, np.float32)); isn = torch.tensor(1.0 if state["d"] is None else 0.0)
    if arm == "B":
        return [s for s, _ in Mm.stepnet_sample(S, Ch, cur, isn, wvec, CFG["bc_samples"], g)][:n_out]
    w_for_g = torch.tensor(I4.cat_vec(shuf_w)) if shuf_w is not None else wvec
    subs = [torch.tensor(N(oracle[len(state["steps"])]))] if oracle is not None and len(state["steps"]) < len(oracle) else list(models["G"].sample(cur, isn, w_for_g, CFG["k_sub"], g))
    per = max(1, CFG["bc_samples"] // len(subs)); cand = {}
    for d_hat in subs:
        goal = torch.nn.functional.pad(d_hat.float(), (0, 9))
        for s, v in Mm.stepnet_sample(S, Ch, cur, isn, goal, per, g)[: max(1, n_out // len(subs) + 1)]:
            cand[s] = max(v, cand.get(s, -1e9))
    return [s for s, _ in sorted(cand.items(), key=lambda x: -x[1])][:n_out]


def arm_BC(arm, models, lib, want, rng, execute=True, budget=BUDGET, Ftool=None, shuf_w=None, oracle=None, t1e_k=None):
    """Beam over chains of depth <= 3. execute=False: intermediate states from F; the budget buys final executions.
    t1e_k: build K complete programs with 0 simulations, then score each once."""
    g = torch.Generator().manual_seed(rng.randrange(1 << 30)); wvec = torch.tensor(I4.cat_vec(want)); P = lib.P
    sims = 0; tried = set(); best = 0.0; t0 = time.time(); finals = []; restarts = 0
    while (sims < budget or not execute or t1e_k is not None) and restarts < 30:
        beam = [{"d": None, "steps": [], "law": None, "score": 0.0}]; restarts += 1; progressed = False
        for depth in (1, 2, 3):
            new = []
            for stt in beam:
                steps_ = [st_ for st_ in gen_steps(arm, models, lib, stt, want, wvec, g, CFG["per_state"], shuf_w, oracle) if tuple(stt["steps"]) + (st_,) not in tried]
                if not (execute and t1e_k is None) and steps_:
                    if stt["d"] is None:
                        d1s = [P.desc[x[0]] for x in steps_]; d2s = [P.desc[x[2]] for x in steps_]; tails = [(x[1], x[3], x[4], x[5]) for x in steps_]
                        X = np.array([np.concatenate([Ftool.N(a_), Ftool.N(b_), Mm.onehots(*t_)]) for a_, b_, t_ in zip(d1s, d2s, tails)], np.float32)
                    else:
                        X = np.array([np.concatenate([Ftool.N(stt["d"]), Ftool.N(P.desc[x[1]]), Mm.onehots(x[0], x[2], x[3], x[4])]) for x in steps_], np.float32)
                    with torch.no_grad():
                        pdz, pvz = Ftool.net(torch.tensor(X))
                    PD = Ftool.N.inv(pdz.numpy()); PV = torch.sigmoid(pvz).numpy()
                for si, step in enumerate(steps_):
                    keyc = tuple(stt["steps"]) + (step,)
                    tried.add(keyc); progressed = True; L = chain_law(lib, stt["law"], step)
                    if execute and t1e_k is None:
                        if sims >= budget:
                            break
                        st, d = E.execute(L); sims += 1
                        if d is None:
                            continue
                        m = E.C.match(want, law_task.categories(d)); best = max(best, m)
                        if m == 1.0:
                            return {"hit": True, "sims": sims, "depth": depth, "s": time.time() - t0}
                    else:
                        d = PD[si]
                        if PV[si] < 0.5:
                            continue
                        m = E.C.match(want, law_task.categories(d)); finals.append((m, depth, L))
                    new.append({"d": d, "steps": stt["steps"] + [step], "law": L, "m": m, "cats": E.key(law_task.categories(d))})
            # ExeDec-style pruning: functional duplicates (same categories and descriptor distance < eps)
            keep = []
            for s_ in sorted(new, key=lambda x: -x["m"]):
                if any(s_["cats"] == k_["cats"] and np.linalg.norm(models["N"](s_["d"]) - models["N"](k_["d"])) < CFG["eps"] for k_ in keep):
                    continue
                keep.append(s_)
            beam = keep[: CFG["beam"]]
            if not beam:
                break
        if not progressed:
            break
        if t1e_k is not None and len(finals) >= 3 * t1e_k:
            break
        if not execute and t1e_k is None and len(finals) >= budget:
            break
    if t1e_k is not None or not execute:
        finals.sort(key=lambda x: (-x[0], x[1])); k = t1e_k if t1e_k is not None else budget; hit = False; used = 0
        for m, dep, L in finals[:k]:
            st, d = E.execute(L); used += 1
            if d is not None and E.C.match(want, law_task.categories(d)) == 1.0:
                hit = True
                if t1e_k is None:
                    break
        return {"hit": hit, "sims": 0 if t1e_k is not None else used, "score_sims": used, "s": time.time() - t0}
    return {"hit": False, "sims": sims, "best": best, "s": time.time() - t0}
