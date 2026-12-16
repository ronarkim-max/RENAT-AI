"""SYN-1 evaluation: sound -> Faust program matching at equal render budgets.
  /home/claude/venv-diff/bin/python scripts/syn/search.py <model_dir> <targets.jsonl> <out.json> <first> <count> [arms]
Targets are programs from a held-out generation seed (structures never trained on); the target sound is rendered
from the hidden program, which no arm ever sees. Metric (independent of the learned model): multi-scale spectral
distance (MSS) between target and candidate renders. Arms:
  rand{B}: B random programs; evo{B}: render-in-the-loop evolution (same mutation operators) with B renders;
  retr8: 8 nearest training programs by the learned audio embedding; lat8: render-free evolution inside the learned
  program->sound space, top-8 rendered; lat8evo56: lat8 then 56 render-in-the-loop evolution renders.
"""
import copy
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

sys.path.append("/usr/local/lib/python3.13/site-packages")  # torch from the system interpreter (same 3.13 ABI)
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FQD_LIB", "full")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import faust_qd as Q  # noqa: E402
import gen as G  # noqa: E402
import model as M  # noqa: E402

torch.set_num_threads(1)
DUR = 4.0


class Renderer:
    def __init__(self):
        import dawdreamer as daw
        self.eng = daw.RenderEngine(G.SR, 1024); self.fp = self.eng.make_faust_processor("f"); self.n = 0

    def __call__(self, expr, width):
        self.n += 1; self.last = (expr, width)
        try:
            self.fp.set_dsp_string(Q.program(tuple_(expr), width)); self.eng.load_graph([(self.fp, [])]); self.eng.render(DUR)
            a = self.eng.get_audio().astype(np.float64)
            return a if np.isfinite(a).all() else None
        except Exception:  # noqa: BLE001
            return None


def tuple_(e):
    return tuple(tuple_(x) if isinstance(x, list) else x for x in e) if isinstance(e, (list, tuple)) else e


def spec(a, n):
    L, R = a[0], a[-1]; out = []
    for x in (0.5 * (L + R), 0.5 * (L - R)):
        h = n // 4; k = 1 + (len(x) - n) // h
        fr = np.lib.stride_tricks.as_strided(x, (k, n), (x.strides[0] * h, x.strides[0])) * np.hanning(n)
        out.append(np.abs(np.fft.rfft(fr, axis=1)))
    return out


BEST = {"d": 99.0, "p": None, "r": None}


def msst(tgt, a):
    """mss of the most recent render, remembering the best program seen in the current arm (for INV-3 libraries)."""
    d = mss(tgt, a)
    if d < BEST["d"] and BEST["r"] is not None:
        BEST["d"] = d; BEST["p"] = BEST["r"].last
    return d


_SPEC_CACHE = {"id": None, "S": {}}


def _spec_t(a, n):
    """the target's spectra are reused across hundreds of candidates in one search (cache keyed by array identity)."""
    if _SPEC_CACHE["id"] != id(a):
        _SPEC_CACHE.update(id=id(a), S={})
    if n not in _SPEC_CACHE["S"]:
        _SPEC_CACHE["S"][n] = spec(a, n)
    return _SPEC_CACHE["S"][n]


def mss(a, b):
    if a is None or b is None:
        return 99.0
    d = 0.0
    for n in (256, 1024, 4096):
        for w, (A, B) in zip((1.0, 0.5), zip(_spec_t(a, n), spec(b, n))):
            eps = 1e-3 * max(A.max(), B.max(), 1e-6)  # -60 dB floor relative to the louder: near-silent bins (e.g. a mono side) do not dominate
            d += w * (np.mean(np.abs(np.log(A + eps) - np.log(B + eps))) + np.linalg.norm(A - B) / (np.linalg.norm(A) + 1e-9))
    return float(d)


# ---------------- program operators (faust_qd grammar) ----------------
def subtrees(e, path=()):
    out = [path] if isinstance(e, (list, tuple)) and e and e[0] not in ("c", "lfo", "lfn") else []
    for i, x in enumerate(e if isinstance(e, (list, tuple)) else []):
        if isinstance(x, (list, tuple)) and x and x[0] not in ("c", "lfo", "lfn"):
            out += subtrees(x, path + (i,))
    return out


def get(e, p):
    for i in p:
        e = e[i]
    return e


def put(e, p, v):
    if not p:
        return v
    e = list(e); e[p[0]] = put(e[p[0]], p[1:], v); return tuple(e)


def depth(e):
    return 1 + max([depth(x) for x in e if isinstance(x, (list, tuple)) and x and x[0] not in ("c", "lfo", "lfn")] or [0])


def mutate(prog):
    e, w = prog
    r = random.random()
    if r < 0.15:
        return (e, round(min(1, max(0, w + random.gauss(0, 0.2))), 3))
    p = random.choice(subtrees(e))
    ne = put(e, p, Q.mutate(tuple_(get(e, p))))
    return (ne, w) if depth(ne) <= 6 else prog


def cross(a, b):
    pa = random.choice(subtrees(a[0])); pb = random.choice(subtrees(b[0]))
    ne = put(a[0], pa, get(b[0], pb))
    return (ne, a[1]) if depth(ne) <= 6 else a


def rand_prog():
    return (tuple_(Q.rsig(0)), round(random.random(), 3))


def key(p):
    return json.dumps(p)


# ---------------- learned space ----------------
class Space:
    def __init__(self, model_dir):
        meta = json.loads(Path(model_dir, "meta.json").read_text()); self.mu, self.sd = meta["mu"], meta["sd"]
        self.net = M.Joint(); self.net.load_state_dict(torch.load(Path(model_dir) / "net.pt")); self.net.eval()
        shards = os.environ["SYN_MEMORY"].split(",") if os.environ.get("SYN_MEMORY") else meta["shards"]  # memory can differ from training data
        meta = dict(meta, shards=shards)
        rows, _ = M.load_shards(meta["shards"])
        self.train_progs = [(tuple_(r["expr"]), r["width"]) for r in rows]
        cache = Path(model_dir) / ("train_za.npy" if not os.environ.get("SYN_MEMORY") else f"mem_za_{zlib.crc32(os.environ['SYN_MEMORY'].encode())}.npy")  # embedding 43 k memories costs ~10 CPU-minutes; do it once per model
        if cache.exists():
            self.train_za = torch.tensor(np.load(cache))
        else:
            Z = []
            with torch.no_grad():  # one memory-mapped shard at a time (the full float16 stack OOM-killed 3 runs on 12-16)
                for p in meta["shards"]:
                    X = np.load(p + ".npy", mmap_mode="r")
                    Z += [self.net.za(torch.tensor((np.asarray(X[i:i + 256], dtype=np.float32) - self.mu) / self.sd)) for i in range(0, len(X), 256)]
            self.train_za = torch.cat(Z)
            np.save(str(cache) + ".tmp.npy", self.train_za.numpy()); Path(str(cache) + ".tmp.npy").replace(cache)

    def za_audio(self, a):
        m = G.features(a).astype(np.float32)
        with torch.no_grad():
            return self.net.za(torch.tensor((m[None] - self.mu) / self.sd))[0]

    def zp(self, progs):
        with torch.no_grad():
            return self.net.zp(M.batch_trees([M.flatten(e, w) for e, w in progs]))

    def retrieve(self, z, k):
        return [self.train_progs[i] for i in torch.topk(self.train_za @ z, k).indices.tolist()]

    def trust_region(self, z, k=8, per=30):
        """SYN-1b: improve each of the k nearest remembered programs locally (1-2 mutations), scored by the predictor;
        keep a mutant only if the predictor prefers it to its anchor. Limits predictor exploitation far from data."""
        out, nev = [], 0
        for a in self.retrieve(z, k):
            C = [a] + [mutate(mutate(a)) if random.random() < 0.4 else mutate(a) for _ in range(per)]
            s = (self.zp(C) @ z).tolist(); nev += len(C)
            out.append(C[int(np.argmax(s))])
        return out, nev

    def latent_search(self, z, k=8, pop=64, gens=25):
        P = self.retrieve(z, pop // 2) + [rand_prog() for _ in range(pop // 2)]
        seen = {}
        for _ in range(gens):
            new = [p for p in P if key(p) not in seen]
            if new:
                s = (self.zp(new) @ z).tolist()
                for p, v in zip(new, s):
                    seen[key(p)] = (v, p)
            elite = [p for _, p in sorted(seen.values(), key=lambda x: -x[0])[:pop // 4]]
            P = elite + [mutate(random.choice(elite)) if random.random() < 0.7 else cross(random.choice(elite), random.choice(elite)) for _ in range(pop - len(elite))]
        return [p for _, p in sorted(seen.values(), key=lambda x: -x[0])[:k]], len(seen)


def evo(R, tgt, budget, init=None):
    """render-in-the-loop (mu+lambda) evolution; init = list of (dist, prog) already rendered (not re-counted)."""
    pool = list(init or []); used = 0
    while used < budget:
        if len(pool) < 4:
            p = rand_prog()
        else:
            elite = sorted(pool, key=lambda x: x[0])[:4]
            p = mutate(random.choice(elite)[1]) if random.random() < 0.7 or len(elite) < 2 else cross(random.choice(elite)[1], random.choice(elite)[1])
        pool.append((msst(tgt, R(*p)), p)); used += 1
    return min(pool, key=lambda x: x[0])


BASE_RSIG = Q.rsig
LIB_RSIG = None
if os.environ.get("SYN_LIB"):
    import library as LIBM
    _lib = json.loads(Path(os.environ["SYN_LIB"]).read_text())["macros"]
    LIB_RSIG = LIBM.install(_lib, float(os.environ.get("SYN_LIB_P", "0.3"))); Q.rsig = BASE_RSIG


def main(model_dir, targets, out, first, count, arms):
    R = Renderer(); S = Space(model_dir) if any(a.startswith(("retr", "lat")) for a in arms) else None
    T = [json.loads(l) for l in open(targets)]; T = [t for t in T if t["ok"]][first:first + count]
    res = []
    if Path(out).exists():
        res = json.loads(Path(out).read_text())["items"]
    done = {r["i"] for r in res}
    for t in T:
        if t["i"] in done:
            continue
        random.seed(1000 + t["i"]); tgt = R(tuple_(t["expr"]), t["width"]); row = {"i": t["i"]}
        z = S.za_audio(tgt) if S else None
        for arm in arms:
            t0 = time.time(); random.seed(zlib.crc32(f"{arm}:{t['i']}".encode())); BEST.update(d=99.0, p=None, r=R)
            if arm.startswith("rand"):
                d = min(msst(tgt, R(*rand_prog())) for _ in range(int(arm[4:])))
            elif arm.startswith("evoL"):  # INV-3: same evolution, library-aware program prior
                Q.rsig = LIB_RSIG
                try:
                    d = evo(R, tgt, int(arm[4:]))[0]
                finally:
                    Q.rsig = BASE_RSIG
            elif arm.startswith("evo"):
                d = evo(R, tgt, int(arm[3:]))[0]
            elif arm == "retr8":
                d = min(msst(tgt, R(*p)) for p in S.retrieve(z, 8))
            elif arm == "hyb8":  # SYN-1b: 4 nearest by memory + 4 best by render-free search (memory anchors the search)
                cands, nev = S.latent_search(z); row["lat_evals"] = nev; rr_ = S.retrieve(z, 4); ks = {key(p) for p in rr_}
                d = min(msst(tgt, R(*p)) for p in rr_ + [p for p in cands if key(p) not in ks][:4])
            elif arm == "tr8":
                cands, nev = S.trust_region(z); row["tr_evals"] = nev
                d = min(msst(tgt, R(*p)) for p in cands)
            elif arm == "latA":  # adaptive compute: render the latent ranking in order, stop at the first match (MSS < 1.5)
                cands, nev = S.latent_search(z); best, used = 99.0, 0
                for p in cands:
                    used += 1; best = min(best, msst(tgt, R(*p)))
                    if best < 1.5:
                        break
                d = best; row["latA_renders"] = used
            elif arm.startswith("lat8"):
                cands, nev = S.latent_search(z); row["lat_evals"] = nev
                rendered = [(msst(tgt, R(*p)), p) for p in cands]
                d = min(rendered)[0] if arm == "lat8" else evo(R, tgt, 56, rendered)[0]
            row[arm] = round(d, 4); row[arm + "_s"] = round(time.time() - t0, 2)
            if BEST["p"] is not None:
                row[arm + "_prog"] = [BEST["p"][0], BEST["p"][1]]
        res.append(row); print(json.dumps(row), flush=True)
        Path(out).write_text(json.dumps({"arms": arms, "items": res}))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), int(a[5]), a[6].split(",") if len(a) > 6 else ["rand8", "evo8", "retr8", "lat8", "evo64", "lat8evo56"])
