"""Hit-law novelty (zero cost, descriptive): how different are the INT-1/INT-2 hit laws from the INT-1 training laws?

Reads (read-only): var/int1/data/pairs.jsonl (training laws), var/int1/full/rows.jsonl, var/int2/full/rows.jsonl,
var/e1/dev3-eval.jsonl (E1 arm A hits on dev_new, for the INT-only target list). No simulation here.

Per hit law:
  size (nodes over f0, f1, out), depth (max), operator counts, constants (how many also occur in training laws);
  exact copy / same skeleton (constants and scale replaced by C) as a training law;
  components: each of f0, f1, out (skeleton) present in the training component pool (f1 read with x0<->x1 swapped,
  so a self-decay term matches either slot);
  nearest training law: token edit distance on prefix notation (no parens; fixed arities make it unambiguous),
  skeleton tokens and full tokens (constants rounded to 2 dp). The x0<->x1/f0<->f1 mirror is tried too.
  Candidates: top 400 training laws by uni+bigram cosine on skeleton tokens, then exact Levenshtein on them.
  This is an upper bound on the true nearest distance (prefilter), reported as such.
Class (first that applies): copy, const-tweak (same skeleton), recombination (every component skeleton seen in
training, combination new), small-mutation (skeleton distance <= 4 tokens), new-structure.
Reference scale: the same nearest-distance search for 200 random training laws against the other training laws.

  python scripts/laws/int_novelty.py <out_json>     (prints a summary; writes per-hit rows + nearest training law)
  python scripts/laws/int_novelty.py listen <out_json> <audio_dir> [n_hits=12] [n_pairs=4]
      renders (scripts/laws/law_render.py) the most novel unique hit law per INT-only target (then other targets),
      plus the nearest training law for n_pairs targets (2 most and 2 least novel), and writes README.md there.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from int1_data import parse, BIN, UN  # noqa: E402

OPS = sorted(BIN | UN)


def swap(t):
    if t[0] == "var":
        return ("var", 1 - t[1])
    if t[0] in ("c", "u"):
        return t
    return (t[0], *[swap(a) for a in t[1:]])


def toks(t, skel):
    if t[0] == "c":
        return ["C" if skel else f"{t[1]:.2f}"]
    if t[0] == "var":
        return [f"x{t[1]}"]
    if t[0] == "u":
        return ["u"]
    out = [t[0]]
    for a in t[1:]:
        out += toks(a, skel)
    return out


def size(t):
    return 1 if t[0] in ("c", "var", "u") else 1 + sum(size(a) for a in t[1:])


def depth(t):
    return 0 if t[0] in ("c", "var", "u") else 1 + max(depth(a) for a in t[1:])


def consts(t):
    if t[0] == "c":
        return [t[1]]
    if t[0] in ("var", "u"):
        return []
    return [c for a in t[1:] for c in consts(a)]


def ops(t):
    if t[0] in ("c", "var", "u"):
        return []
    return [t[0]] + [o for a in t[1:] for o in ops(a)]


def orient(L):
    """Both orientations: as written, and mirrored (x0<->x1, f0<->f1)."""
    return [(L["f"][0], L["f"][1], L["out"]), (swap(L["f"][1]), swap(L["f"][0]), swap(L["out"]))]


def seq(o, sc, skel):
    s = ["S" if skel else f"s{sc:.2f}"]
    for name, e in zip(("|f0", "|f1", "|out"), o):
        s += [name] + toks(e, skel)
    return s


def info(text):
    L = parse(text)
    es = [L["f"][0], L["f"][1], L["out"]]
    o = orient(L)
    sk = [" ".join(seq(x, L["scale"], True)) for x in o]
    ex = [" ".join(seq(x, L["scale"], False)) for x in o]
    return {"L": L, "skel_key": min(sk), "exact_key": min(ex), "skel_seqs": [seq(x, 0, True) for x in o],
            "full_seqs": [seq(x, L["scale"], False) for x in o],
            "comp": [" ".join(toks(es[0], True)), " ".join(toks(swap(es[1]), True)), " ".join(toks(es[2], True))],
            "size": sum(size(e) for e in es), "depth": max(depth(e) for e in es),
            "ops": Counter(o2 for e in es for o2 in ops(e)), "consts": [c for e in es for c in consts(e)],
            "scale": L["scale"]}


def lev_batch(a, B):
    """Levenshtein from token-id list a to each row of B (list of id lists), vectorised over B."""
    K = len(B); lb = np.array([len(b) for b in B]); m = lb.max()
    P = np.full((K, m), -1, np.int64)
    for k, b in enumerate(B):
        P[k, :len(b)] = b
    prev = np.tile(np.arange(m + 1), (K, 1))
    for i, ta in enumerate(a, 1):
        cur = np.empty_like(prev); cur[:, 0] = i
        sub = prev[:, :-1] + (P != ta)
        dele = prev[:, 1:] + 1
        best = np.minimum(sub, dele)
        for j in range(m):
            cur[:, j + 1] = np.minimum(best[:, j], cur[:, j] + 1)
        prev = cur
    return prev[np.arange(K), lb]


class Index:
    def __init__(self, infos):
        self.infos = infos
        self.vocab = {}
        rows, cols = [], []
        self.sk_ids = [self.ids(x["skel_seqs"][0]) for x in infos]
        self.fu_ids = [self.ids(x["full_seqs"][0]) for x in infos]
        for r, s in enumerate(self.sk_ids):
            for f in self.feats(s):
                rows.append(r); cols.append(f)
        M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(infos), 1 << 20))
        n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-9
        self.M = sparse.diags(1 / n) @ M

    def ids(self, s):
        return [self.vocab.setdefault(t, len(self.vocab)) for t in s]

    @staticmethod
    def feats(ids):
        return [hash(("u", a)) % (1 << 20) for a in ids] + [hash(("b", a, b)) % (1 << 20) for a, b in zip(ids, ids[1:])]

    def nearest(self, x, top=400, exclude=None):
        best = None
        for o in range(2):
            sid = self.ids(x["skel_seqs"][o]); fid = self.ids(x["full_seqs"][o])
            v = np.zeros(1 << 20); f = self.feats(sid)
            np.add.at(v, f, 1.0); v /= np.linalg.norm(v) + 1e-9
            sc = self.M @ v
            if exclude is not None:
                sc[exclude] = -1
            cand = np.argsort(-sc)[:top]
            ds = lev_batch(sid, [self.sk_ids[c] for c in cand])
            df = lev_batch(fid, [self.fu_ids[c] for c in cand])
            k = int(np.lexsort((ds, df))[0])
            r = (int(df[k]), int(ds[k]), int(cand[k]), int(ds.min()))
            if best is None or r[:2] < best[:2]:
                best = r
        return {"full_dist": best[0], "skel_dist_of_nearest": best[1], "nearest_idx": best[2], "min_skel_dist": best[3],
                "full_len": len(x["full_seqs"][0])}


def main(out_json):
    tr_rows = [json.loads(ln) for ln in open(ROOT / "var/int1/data/pairs.jsonl")]
    by_law = defaultdict(list)
    for r in tr_rows:
        by_law[r["law"]].append(r["combo"])
    tr_laws = sorted(by_law)
    tr = [info(t) for t in tr_laws]
    exact = {x["exact_key"] for x in tr}; skel = {x["skel_key"] for x in tr}
    fpool = {c for x in tr for c in x["comp"][:2]}; opool = {x["comp"][2] for x in tr}
    tr_consts = {round(c, 2) for x in tr for c in x["consts"]}
    tr_scales = Counter(round(x["scale"], 2) for x in tr)
    idx = Index(tr)

    hits = []
    for src, f in (("INT-1", "var/int1/full/rows.jsonl"), ("INT-2", "var/int2/full/rows.jsonl")):
        for ln in open(ROOT / f):
            r = json.loads(ln)
            if r["hit"]:
                hits.append({"src": src, "arm": r["arm"], "combo": r["combo"], "sseed": r["sseed"], "law": r["hit_law"]})
    e1a = {tuple(r["combo"]) for r in map(json.loads, open(ROOT / "var/e1/dev3-eval.jsonl"))
           if r["set"] == "dev_new" and r["arm"] == "A" and r["hit"]}
    int_t = {tuple(h["combo"]) for h in hits}
    only_int = int_t - e1a

    out = []
    for h in hits:
        x = info(h["law"])
        comp_seen = [x["comp"][0] in fpool, x["comp"][1] in fpool, x["comp"][2] in opool]
        nn = idx.nearest(x)
        cls = ("copy" if x["exact_key"] in exact else "const-tweak" if x["skel_key"] in skel else
               "recombination" if all(comp_seen) else "small-mutation" if nn["min_skel_dist"] <= 4 else "new-structure")
        out.append(h | {"int_only_target": tuple(h["combo"]) in only_int, "size": x["size"], "depth": x["depth"],
                        "ops": dict(x["ops"]), "n_consts": len(x["consts"]),
                        "consts_seen": sum(round(c, 2) in tr_consts for c in x["consts"]),
                        "scale_seen": round(x["scale"], 2) in tr_scales, "comp_seen": comp_seen, "class": cls,
                        **nn, "rel_full_dist": round(nn["full_dist"] / nn["full_len"], 3),
                        "nearest_law": tr_laws[nn["nearest_idx"]], "nearest_combos": by_law[tr_laws[nn["nearest_idx"]]][:3]})

    rnd = random.Random(0); ref = []
    for i in rnd.sample(range(len(tr)), 200):
        nn = idx.nearest(tr[i], exclude=[i]); ref.append((nn["full_dist"], nn["min_skel_dist"], nn["full_len"]))
    ref = np.array(ref)

    def summ(rows, tag):
        if not rows:
            return {}
        u = {r["law"]: r for r in rows}.values()
        fd = np.array([r["full_dist"] for r in u]); sd = np.array([r["min_skel_dist"] for r in u])
        rd = np.array([r["rel_full_dist"] for r in u])
        return {"set": tag, "hits": len(rows), "unique_laws": len(u), "targets": len({tuple(r["combo"]) for r in rows}),
                "class": dict(Counter(r["class"] for r in u)),
                "size_mean": round(float(np.mean([r["size"] for r in u])), 1),
                "depth_mean": round(float(np.mean([r["depth"] for r in u])), 2),
                "full_dist_median": float(np.median(fd)), "full_dist_iqr": [float(np.percentile(fd, 25)), float(np.percentile(fd, 75))],
                "rel_full_dist_median": round(float(np.median(rd)), 3),
                "skel_dist_median": float(np.median(sd)), "skel_dist0_share": round(float(np.mean(sd == 0)), 3),
                "skel_dist_le4_share": round(float(np.mean(sd <= 4)), 3),
                "all_components_seen_share": round(float(np.mean([all(r["comp_seen"]) for r in u])), 3),
                "components_seen_share": round(float(np.mean([c for r in u for c in r["comp_seen"]])), 3),
                "consts_seen_share": round(sum(r["consts_seen"] for r in u) / max(1, sum(r["n_consts"] for r in u)), 3),
                "scale_seen_share": round(float(np.mean([r["scale_seen"] for r in u])), 3),
                "op_share": {k: round(v / sum(sum(r["ops"].values()) for r in u), 3)
                             for k, v in sorted(Counter(o for r in u for o, n in r["ops"].items() for _ in range(n)).items())}}

    tr_ops = Counter(o for x in tr for o, n in x["ops"].items() for _ in range(n)); tot = sum(tr_ops.values())
    S = {"train": {"unique_laws": len(tr), "size_mean": round(float(np.mean([x["size"] for x in tr])), 1),
                   "depth_mean": round(float(np.mean([x["depth"] for x in tr])), 2),
                   "distinct_consts": len(tr_consts), "distinct_scales": len(tr_scales),
                   "f_component_pool": len(fpool), "out_component_pool": len(opool),
                   "op_share": {k: round(v / tot, 3) for k, v in sorted(tr_ops.items())},
                   "nn_ref_200": {"full_dist_median": float(np.median(ref[:, 0])), "skel_dist_median": float(np.median(ref[:, 1])),
                                  "skel_dist0_share": round(float(np.mean(ref[:, 1] == 0)), 3),
                                  "rel_full_dist_median": round(float(np.median(ref[:, 0] / ref[:, 2])), 3)}},
         "all_hits": summ(out, "all"), "int1": summ([r for r in out if r["src"] == "INT-1"], "INT-1"),
         "int2": summ([r for r in out if r["src"] == "INT-2"], "INT-2"),
         "int_only": summ([r for r in out if r["int_only_target"]], "INT-only targets"),
         "int_only_targets": sorted(map(list, only_int))}
    Path(out_json).write_text(json.dumps({"summary": S, "hits": out}, indent=1))
    print(json.dumps(S, indent=1))


def listen(nov_json, out_dir, n_hits=12, n_pairs=4):
    from law_render import render, ATTRS
    D = json.load(open(nov_json)); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    uniq = list({h["law"]: h for h in D["hits"]}.values())
    key = lambda h: (h["min_skel_dist"], h["full_dist"])
    best = {}
    for h in uniq:
        t = tuple(h["combo"])
        if t not in best or key(h) > key(best[t]):
            best[t] = h
    pick = sorted(best.values(), key=lambda h: (not h["int_only_target"], -h["min_skel_dist"], -h["full_dist"]))[:n_hits]
    order = sorted(range(len(pick)), key=lambda i: key(pick[i]))
    half = n_pairs // 2
    pair_ids = set(order[-half:]) | set(order[:n_pairs - half])
    rows = []
    for i, h in enumerate(pick):
        tag = f"{i + 1:02d}"
        a = render(h["law"], out / f"{tag}_hit_{h['src'].lower()}_{h['arm']}.wav", h["combo"])
        rows.append((tag, "hit", h, a))
        if i in pair_ids:
            b = render(h["nearest_law"], out / f"{tag}_nearest_train.wav", h["nearest_combos"][0])
            rows.append((tag, "nearest training law", h, b))
    (out / "attributes.json").write_text(json.dumps([r[3] | {"pair": r[0], "role": r[1]} for r in rows], indent=1))
    L = ["# INT hit-law listening set (descriptive, exploratory; not committed)", "",
         "Rendered by `scripts/laws/law_render.py`: 12 s. The first 6 s use constant drive (pace, regularity, memory, drift).",
         "The last 6 s use step drive (the step comes at 2 s). The drone pitch follows y. Plucks fall on the law's own cycles.",
         "`target` = the dev_new combination the hit was scored for (pace/regularity/memory/gain/step/drift).",
         "For a nearest-training row it is that law's training label. `measured` = what `law_render` measured on this render.",
         "Novelty: `skel` = token edit distance to the nearest training law, constants ignored (0 = only constants/scale changed).",
         "`full` = the same with constants. Training laws are this far from each other: median full 4, skel 2.",
         "`comp seen` = whether f0/f1/out each occur in training (out is the readout).", "",
         "| # | role | source | INT-only | target | measured (pace/reg/mem/step/drift) | class | skel | full | comp seen f0/f1/out | file |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, role, h, a in rows:
        m = a.get("measured") or {}
        ms = "/".join(str(m.get(k, "?")) for k in ("pace", "regularity", "memory", "step", "drift"))
        tgt = "/".join(h["combo"] if role == "hit" else h["nearest_combos"][0])
        cs = "/".join("y" if c else "n" for c in h["comp_seen"])
        if role == "hit":
            L.append(f"| {tag} | hit | {h['src']} {h['arm']} s{h['sseed']} | {'yes' if h['int_only_target'] else 'no'} | {tgt} | {ms} | "
                     f"{h['class']} | {h['min_skel_dist']} | {h['full_dist']} | {cs} | `{a['wav']}` |")
        else:
            L.append(f"| {tag} | nearest train | INT-1 training data | | {tgt} | {ms} | | | | | `{a['wav']}` |")
    L += ["", "Laws (text) and full render attributes: `attributes.json`."]
    (out / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "listen":
        listen(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
    else:
        main(sys.argv[1])
