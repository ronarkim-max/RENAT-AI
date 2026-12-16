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
