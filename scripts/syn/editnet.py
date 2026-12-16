"""SYN-4: residual-conditioned structural edit network (draft prereg research/genesis/syn-2026-12-15/PREREG-SYN4-DRAFT.md).
Absorbed from Ganeshan, Jones, Ritchie (arXiv 2406.02383): learn from self-supervised corruption pairs which node of the
current program to change, given the render of the current program and the target sound.
  python scripts/syn/editnet.py pairs <out prefix> <n> <seed>      # corruption pairs from the training memory
Each pair: target P (from m2's training shards), current Q = one recorded mutation of P, both rendered.
Label: the flatten() node index (in Q) of the root of the smallest subtree where P and Q differ, and the kind
(0 = parameters only, 1 = structure replaced, 2 = stereo width)."""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.append("/usr/local/lib/python3.13/site-packages")
import gen as G  # noqa: E402
import model as M  # noqa: E402
import search as S  # noqa: E402


def is_node(x):
    return isinstance(x, (list, tuple)) and len(x) > 0


def children(e):
    """the sub-expressions flatten() visits as children (leaf functions c/lfo/lfn with only numbers are leaves)."""
    if e[0] in ("c", "lfo", "lfn") and (len(e) < 2 or not isinstance(e[1], (list, tuple))):
        return []
    return [x for x in e[1:] if is_node(x)]


def diff_root(a, b):
    """path (child ordinals) of the smallest subtree of b that differs from a, and whether its structure changed."""
    if a == b:
        return None
    ca, cb = children(a), children(b)
    if a[0] != b[0] or len(ca) != len(cb):
        return (), 1
    nums_a = [x for x in a[1:] if not is_node(x)]; nums_b = [x for x in b[1:] if not is_node(x)]
    bad = [i for i, (x, y) in enumerate(zip(ca, cb)) if x != y]
    if nums_a != nums_b or len(bad) != 1:
        return (), (0 if all(x[0] == y[0] for x, y in zip(ca, cb)) and nums_a != nums_b and not bad else 1)
    r = diff_root(ca[bad[0]], cb[bad[0]])
    return (bad[0],) + r[0], r[1]


def node_index(expr, cpath):
    """flatten() pre-order index (root node 0 = the width node, expr = node 1) of the node at child-ordinal path."""
    counter = [0]; target = [None]

    def walk(e, path):
        counter[0] += 1
        if path == cpath:
            target[0] = counter[0]
        for k, c in enumerate(children(e)):
            walk(c, path + (k,))
    walk(expr, ())
    return target[0]


def pairs(out, n, seed):
    random.seed(seed); np.random.seed(seed)
    meta = json.loads(Path("var/syn/m2/meta.json").read_text()); rows, _ = M.load_shards(meta["shards"])
    progs = [(S.tuple_(r["expr"]), r["width"]) for r in rows]; R = S.Renderer()
    recs, fq, fp = [], [], []
    while len(recs) < n:
        P = random.choice(progs); Qp = S.mutate(P)
        if Qp == P:
            continue
        if Qp[0] == P[0]:
            path, kind = (), 2
            node = 0
        else:
            path, kind = diff_root(P[0], Qp[0]); node = node_index(Qp[0], path)
        a, b = R(*Qp), R(*P)
        if a is None or b is None or not (np.sqrt(np.mean(a ** 2)) > 1e-3 and np.sqrt(np.mean(b ** 2)) > 1e-3):
            continue
        assert node is not None and node < len(M.flatten(*Qp)[0])
        recs.append({"cur": [Qp[0], Qp[1]], "tgt": [P[0], P[1]], "node": node, "kind": kind, "n_nodes": int(len(M.flatten(*Qp)[0]))})
        fq.append(G.features(a).astype(np.float16)); fp.append(G.features(b).astype(np.float16))
        if len(recs) % 1000 == 0:
            print(json.dumps({"pairs": len(recs)}), flush=True)
    with open(out + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    np.save(out + "-cur.npy", np.stack(fq)); np.save(out + "-tgt.npy", np.stack(fp))


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        pairs(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))


# ---------------- edit network ----------------
def node_states(P, B):
    """ProgEnc.forward, but returning every node's state (frozen m2 encoder)."""
    import torch
    T, Pm, Mm, par, slot, dep, roots = B
    x = P.te(T) + P.pp(torch.cat([Pm * Mm, Mm], 1)); h = x.clone(); agg = torch.zeros_like(x)
    for d in range(int(dep.max()), -1, -1):
        idx = (dep == d).nonzero(as_tuple=True)[0]
        hd = P.norm(x[idx] + P.up(torch.cat([x[idx], agg[idx]], 1))); h = h.index_copy(0, idx, hd)
        ch = idx[par[idx] >= 0]
        if len(ch):
            agg = agg.index_add(0, par[ch], torch.einsum("nd,nde->ne", h[ch], P.slot[slot[ch]]))
    return h


def load_pairs(prefixes):
    R, C, T = [], [], []
    for p in prefixes:
        R += [json.loads(l) for l in open(p + ".jsonl")]; C.append(np.load(p + "-cur.npy", mmap_mode="r")); T.append(np.load(p + "-tgt.npy", mmap_mode="r"))
    return R, C, T


def make_net():
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, d=192, a=256):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(d + 2 * a, 256), nn.GELU(), nn.Linear(256, 1))
            self.kind = nn.Sequential(nn.Linear(2 * a, 128), nn.GELU(), nn.Linear(128, 3))
    return Head()


def encode_batch(J, mu, sd, recs, cur, tgt, shuffle=False):
    import torch
    with torch.no_grad():
        trees = [M.flatten(S.tuple_(r["cur"][0]), r["cur"][1]) for r in recs]; B = M.batch_trees(trees)
        h = node_states(J.P, B)
        fc = torch.tensor((np.asarray(cur, dtype=np.float32) - mu) / sd); ft = torch.tensor((np.asarray(tgt, dtype=np.float32) - mu) / sd)
        ac, at = J.A(fc), J.A(ft)
        if shuffle:  # control: the residual of a different pair
            perm = torch.roll(torch.arange(len(recs)), 1); ac, at = ac[perm], at[perm]
    sizes = [len(t[0]) for t in trees]
    return h, B[6], sizes, torch.cat([at - ac, ac], 1)


def node_logits(head, h, roots, sizes, ctx):
    import torch
    rep = torch.repeat_interleave(ctx, torch.tensor(sizes), 0)
    s = head.node(torch.cat([h, rep], 1)).squeeze(-1)
    return torch.split(s, sizes)


def train_edit(out, train_prefixes, epochs=6, shuffle=False, seed=0):
    import torch
    torch.manual_seed(seed); random.seed(seed); torch.set_num_threads(1)
    meta = json.loads(Path("var/syn/m2/meta.json").read_text()); mu, sd = meta["mu"], meta["sd"]
    J = M.Joint(); J.load_state_dict(torch.load("var/syn/m2/net.pt")); J.eval()
    R, C, T = load_pairs(train_prefixes); idx = [(s, i) for s in range(len(C)) for i in range(len(C[s]))]
    off = np.cumsum([0] + [len(c) for c in C]); head = make_net(); opt = torch.optim.AdamW(head.parameters(), 1e-3)
    for ep in range(epochs):
        random.shuffle(idx); tot = n = 0
        for k in range(0, len(idx), 64):
            bi = idx[k:k + 64]; recs = [R[off[s] + i] for s, i in bi]
            h, roots, sizes, ctx = encode_batch(J, mu, sd, recs, np.stack([C[s][i] for s, i in bi]), np.stack([T[s][i] for s, i in bi]), shuffle)
            L = node_logits(head, h, roots, sizes, ctx)
            loss = sum(torch.nn.functional.cross_entropy(l[None], torch.tensor([r["node"]])) for l, r in zip(L, recs)) / len(recs)
            loss = loss + torch.nn.functional.cross_entropy(head.kind(ctx), torch.tensor([r["kind"] for r in recs]))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); n += 1
        print(json.dumps({"epoch": ep, "loss": round(tot / n, 4)}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); torch.save(head.state_dict(), Path(out) / "head.pt")
    Path(out, "meta.json").write_text(json.dumps({"shuffle": shuffle, "train": train_prefixes}))


def eval_edit(model_dirs, prefixes, out):
    import torch
    meta = json.loads(Path("var/syn/m2/meta.json").read_text()); mu, sd = meta["mu"], meta["sd"]
    J = M.Joint(); J.load_state_dict(torch.load("var/syn/m2/net.pt")); J.eval()
    R, C, T = load_pairs(prefixes); cur = np.concatenate([np.asarray(c) for c in C]); tgt = np.concatenate([np.asarray(t) for t in T])
    res = {"n": len(R), "uniform_top1": float(np.mean([1 / r["n_nodes"] for r in R])),
           "uniform_top3": float(np.mean([min(3, r["n_nodes"]) / r["n_nodes"] for r in R]))}
    for md in model_dirs:
        head = make_net(); head.load_state_dict(torch.load(Path(md) / "head.pt")); head.eval(); sh = json.loads(Path(md, "meta.json").read_text())["shuffle"]
        t1 = t3 = kd = 0
        with torch.no_grad():
            for k in range(0, len(R), 128):
                recs = R[k:k + 128]; h, roots, sizes, ctx = encode_batch(J, mu, sd, recs, cur[k:k + 128], tgt[k:k + 128], sh)
                for l, r in zip(node_logits(head, h, roots, sizes, ctx), recs):
                    o = torch.argsort(l, descending=True).tolist(); t1 += o[0] == r["node"]; t3 += r["node"] in o[:3]
                kd += int((head.kind(ctx).argmax(1) == torch.tensor([r["kind"] for r in recs])).sum())
        res[Path(md).name] = {"top1": t1 / len(R), "top3": t3 / len(R), "kind_acc": kd / len(R)}
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__" and sys.argv[1] in ("train", "train-shuf", "eval"):
    if sys.argv[1] == "eval":
        eval_edit(sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4])
    else:
        train_edit(sys.argv[2], sys.argv[3].split(","), shuffle=sys.argv[1] == "train-shuf")
