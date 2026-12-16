"""SYN-2: execution-fed program synthesis with compile-once continuous optimisation, at equal wall-clock.
Key measured fact (12-16): a Faust program whose numbers are exposed as sliders compiles once, after which each new
parameter setting renders 10-50x faster than recompiling (DawDreamer LLVM; /tmp/pspeed.py). So structure choice (memory,
mutation) and continuous parameters (CMA-ES; DIFF-1: CMA > gradient) are searched at different costs.
Arms (same wall-clock per target, one CPU thread; metric MSS as in SYN-1):
  evoT  render-in-the-loop evolution (recompile every candidate), until time is up
  retr8 the 8 nearest remembered programs (SYN m2 memory), rendered
  RC    retr8, then CMA-ES over the numbers of the 2 best structures (compile once each), until time is up
  RCS   RC, but every few CMA generations the incumbent structure is mutated (recompile) and CMA continues there:
        discrete synthesis + continuous optimisation + real execution feedback
  /home/claude/venv-diff/bin/python scripts/syn/syn2.py <model_dir> <targets.jsonl> <out.json> <first> <count> <seconds> [arms]
"""
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

sys.path.append("/usr/local/lib/python3.13/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FQD_LIB", "full")
import cma  # noqa: E402
import numpy as np  # noqa: E402

import search as S  # noqa: E402
import fastmss as M  # noqa: E402

Q = S.Q
BASE = 900000.0


def paramify(expr, width):
    """numbers -> hslider("p{k}") where they reach the Faust source verbatim (values that s2s transforms stay fixed)."""
    vals = []

    def mark(x):
        if isinstance(x, (list, tuple)):
            return tuple(mark(y) for y in x)
        if isinstance(x, float):
            vals.append(x); return BASE + len(vals) - 1 + 0.5
        return x
    src = Q.program(mark(S.tuple_(expr)), width); free = []
    for k, v in enumerate(vals):
        tok = repr(BASE + k + 0.5)
        if tok in src:
            lo, hi = (v / 4, v * 4) if v > 0 else ((v * 4, v / 4) if v < 0 else (-1.0, 1.0))
            src = src.replace(tok, f'hslider("p{k}",{v},{min(lo, hi)},{max(lo, hi)},0.00001)'); free.append((k, v, min(lo, hi), max(lo, hi)))
        else:
            src = src.replace(repr(BASE + k + 0.5), repr(v))
    # numbers that s2s transformed are fixed at their original value (re-render the plain program for those)
    if any(repr(BASE + k + 0.5)[:6] in src for k in range(len(vals))):
        return None, []
    return src, free


class Compiled:
    def __init__(self, R, expr, width):
        self.R, self.expr, self.width = R, S.tuple_(expr), width
        self.src, self.free = paramify(expr, width); self.ok = False
        if self.src is None:
            return
        try:
            plain = R(self.expr, width)  # the program as written
            R.fp.set_dsp_string(self.src); R.eng.load_graph([(R.fp, [])])
            # s2s transforms some numbers in Python (e.g. wah depth); if exposing them changed the sound, do not trust it
            self.ok = plain is not None and S.mss(plain, self.render(self.x0())) < 0.3
        except Exception:  # noqa: BLE001
            self.ok = False

    def x0(self):
        """CMA works in a normalised space: log-ratio for positive values, linear for others."""
        return np.zeros(len(self.free))

    @staticmethod
    def value(v, lo, hi, u):
        """one mapping for the slider and for the written-back program (SYN-3 found program() skipped the clip)."""
        val = v * math.exp(float(np.clip(u, -1.3, 1.3))) if v > 0 else v + u * (hi - lo) / 4
        return float(np.clip(val, lo, hi))  # the Faust hslider clamps to [lo, hi] as well

    def setx(self, x):
        for (k, v, lo, hi), u in zip(self.free, x):
            self.R.fp.set_parameter(f"/dawdreamer/p{k}", self.value(v, lo, hi, u))

    def render(self, x):
        self.R.n += 1
        try:
            self.setx(x); self.R.eng.render(S.DUR); a = self.R.eng.get_audio().astype(np.float64)
            a = a if np.isfinite(a).all() else None
            if TRACE.prefix:
                TRACE.add(self.program(x), a)
            return a
        except Exception:  # noqa: BLE001
            return None

    def program(self, x):
        """the concrete program (numbers written back) for logging / later reuse."""
        vals = {k: self.value(v, lo, hi, u) for (k, v, lo, hi), u in zip(self.free, x)}
        it = iter(range(10 ** 6))

        def put(e):
            if isinstance(e, tuple):
                return tuple(put(y) for y in e)
            if isinstance(e, float):
                k = next(it); return float(f"{vals.get(k, e):.6g}")
            return e
        return put(self.expr), self.width


def cma_on(R, tgt, prog, deadline, best, dist=None):
    dist = dist or S.mss
    C = Compiled(R, *prog)
    if not C.ok or not C.free:
        return best
    es = cma.CMAEvolutionStrategy(C.x0(), 0.4, {"popsize": 8, "verbose": -9, "seed": random.randint(1, 10 ** 6)})
    while time.time() < deadline and not es.stop():
        X = es.ask(); F = []
        for x in X:
            d = dist(tgt, C.render(x)); F.append(d)
            if d < best[0]:
                best = (d, C.program(x))
            if time.time() >= deadline:
                break
        if len(F) == len(X):
            es.tell(X, F)
    return best


def cma_tiered(R, tgt, prog, deadline, best, pop=24, top=3):
    """SYN-3 tiered screening: CMA ranks a larger population by the cheap screen distance; only the top few of each
    generation get the exact distance, which alone decides the returned best."""
    C = Compiled(R, *prog)
    if not C.ok or not C.free:
        return best
    es = cma.CMAEvolutionStrategy(C.x0(), 0.4, {"popsize": pop, "verbose": -9, "seed": random.randint(1, 10 ** 6)})
    while time.time() < deadline and not es.stop():
        X = es.ask(); F = []; A = []
        for x in X:
            a = C.render(x); A.append(a); F.append(M.mss_screen(tgt, a))
            if time.time() >= deadline:
                break
        for j in np.argsort(F)[:top]:
            d = M.mss_exact(tgt, A[j])
            if d < best[0]:
                best = (d, C.program(X[j]))
        if len(F) == len(X):
            es.tell(X, F)
    return best


class Trace:
    """SOAR/CodeIt-style hindsight: every rendered (program, sound) pair is a correct example for its own sound.
    Kept (subsampled) as training data near the real target distribution (env SYN_TRACE=<prefix>)."""
    def __init__(self, prefix, keep=0.15):
        self.prefix, self.keep, self.rows, self.mels = prefix, keep, [], []

    def add(self, prog, a):
        if self.prefix and a is not None and random.random() < self.keep and np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
            import gen as G
            self.rows.append({"expr": prog[0], "width": prog[1], "ok": True, "k": len(self.mels)}); self.mels.append(G.features(a).astype(np.float16))

    def flush(self):
        if self.prefix and self.mels:
            with open(self.prefix + ".jsonl", "w") as f:
                for r in self.rows:
                    f.write(json.dumps(r) + "\n")
            np.save(self.prefix + ".npy", np.stack(self.mels))


TRACE = Trace(os.environ.get("SYN_TRACE"))


class TracingRenderer(S.Renderer):
    def __call__(self, expr, width):
        a = super().__call__(expr, width); TRACE.add((S.tuple_(expr), width), a); return a


def run_target(R, SP, t, arms, secs):
    random.seed(t["i"]); tgt = R(S.tuple_(t["expr"]), t["width"]); row = {"i": t["i"]}
    z = SP.za_audio(tgt) if SP else None
    for arm in arms:
        random.seed(zlib.crc32(f"{arm}:{t['i']}".encode())); t0 = time.time(); deadline = t0 + secs; n0 = R.n
        if arm == "evoT":
            pool = []
            while time.time() < deadline:
                if len(pool) < 4:
                    p = S.rand_prog()
                else:
                    el = sorted(pool, key=lambda x: x[0])[:4]; p = S.mutate(random.choice(el)[1]) if random.random() < 0.7 else S.cross(random.choice(el)[1], random.choice(el)[1])
                pool.append((S.mss(tgt, R(*p)), p))
            best = min(pool, key=lambda x: x[0])
        else:
            ret = [(S.mss(tgt, R(*p)), p) for p in SP.retrieve(z, 8)]; best = min(ret, key=lambda x: x[0])
            if arm in ("RC32", "RCT"):
                top = sorted(ret, key=lambda x: x[0])[:2]; fn = (lambda *a: cma_on(*a, dist=M.mss_exact)) if arm == "RC32" else cma_tiered
                for j, (_, p) in enumerate(top):
                    best = fn(R, tgt, p, time.time() + (deadline - time.time()) * (0.5 if j == 0 else 1.0), best)
                best = (S.mss(tgt, R(*best[1])), best[1])  # report the reference distance of a fresh render, as every arm
            if arm in ("RC", "RCS"):
                top = sorted(ret, key=lambda x: x[0])[:2]
                if arm == "RC":
                    for j, (_, p) in enumerate(top):  # half the remaining time each
                        best = cma_on(R, tgt, p, time.time() + (deadline - time.time()) * (0.5 if j == 0 else 1.0), best)
                else:
                    cur = best
                    while time.time() < deadline:
                        slot = min(deadline, time.time() + secs / 6)
                        before = cur[0]; cur = cma_on(R, tgt, cur[1], slot, cur)
                        best = min(best, cur, key=lambda x: x[0])
                        if time.time() < deadline:  # structural move from the incumbent, kept only if it renders better
                            m = S.mutate(best[1]); d = S.mss(tgt, R(*m))
                            cur = (d, m) if d < best[0] * 1.15 else best
        row[arm] = round(best[0], 4); row[arm + "_renders"] = R.n - n0; row[arm + "_prog"] = [best[1][0], best[1][1]]
    return row


def main(md, tp, out, first, count, secs, arms):
    R = TracingRenderer(); SP = S.Space(md) if any(a != "evoT" for a in arms) else None
    T = [json.loads(l) for l in open(tp)]; T = [t for t in T if t["ok"]][first:first + count]
    res = json.loads(Path(out).read_text())["items"] if Path(out).exists() else []
    done = {r["i"] for r in res}
    for t in T:
        if t["i"] in done:
            continue
        row = run_target(R, SP, t, arms, secs); res.append(row)
        print(json.dumps({k: v for k, v in row.items() if not k.endswith("_prog")}), flush=True)
        Path(out).write_text(json.dumps({"arms": arms, "seconds": secs, "items": res})); TRACE.flush()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), int(a[5]), float(a[6]), a[7].split(",") if len(a) > 7 else ["evoT", "retr8", "RC", "RCS"])
