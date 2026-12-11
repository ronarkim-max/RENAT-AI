"""Python <-> Rust (rust/renat-core) parity for the migrated slice. Skipped when the binary is not built:
   cargo build --release --manifest-path rust/renat-core/Cargo.toml"""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from genesis import rft
from genesis.util import canonical, sha256_obj

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "rust" / "renat-core" / "target" / "release" / "renat"


def run(args, stdin=""):
    p = subprocess.run([str(BIN), *args], input=stdin.encode(), capture_output=True)
    return p.returncode, p.stdout.decode()


def rnd_value(r, depth=0):
    k = r.randrange(7 if depth < 3 else 4)
    if k == 0:
        return r.choice([None, True, False])
    if k == 1:
        return r.randint(-10**15, 10**15)
    if k == 2:
        return r.choice([r.uniform(-1, 1) * 10 ** r.randint(-12, 22), 0.0, -0.0, 1e16, 1e-5, 0.1, 100.0, 5e-324, 1.7976931348623157e308])
    if k == 3:
        return "".join(r.choice(["a", "Z", "가", "😀", "\u0001", "\n", "\t", '"', "\\", " ", "\x7f", "é", "�"]) for _ in range(r.randint(0, 8)))
    if k == 4:
        return [rnd_value(r, depth + 1) for _ in range(r.randint(0, 4))]
    return {f"{r.choice(['', 'B', 'a', '😀', 'ﬀ', '가', '\u0002'])}k{r.randint(0, 99)}{r.choice(['', 'é', '😀', 'ﬀ'])}": rnd_value(r, depth + 1)
            for _ in range(r.randint(0, 4))}


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustParity(unittest.TestCase):
    def test_canonical_and_hash_fuzz(self):
        r = random.Random(7)
        for _ in range(400):
            v = rnd_value(r)
            s = json.dumps(v, ensure_ascii=False)
            code, out = run(["canon", "genesis"], s)
            self.assertEqual(code, 0)
            self.assertEqual(out, canonical(v), s)
            self.assertEqual(run(["hash-obj"], s)[1].strip(), sha256_obj(v))

    def test_real_experience_hashes(self):
        f = REPO / "research/genesis/lce/lce001-v1-runs-2026-12-10/run-qwen4b-cpu-v3.2.jsonl"
        for line in f.read_text("utf-8").splitlines():
            v = json.loads(line)
            self.assertEqual(run(["hash-obj"], line)[1].strip(), sha256_obj(v))

    def test_rft_select_parity(self):
        r = random.Random(3)
        cases = rft.dev_cases()
        rows = []
        for c in cases:
            for s in range(3):
                ok = r.random() < 0.6
                beta = r.choice([1.0, 2.0, r.uniform(0, 3)])  # duplicate plans exercise the distinct-plan rule
                rows.append({"case": c["id"], "family": c["family"], "sample": s, "brief": c["brief"], "hash": f"h{c['id']}{s}",
                             "plan": {"laws": [{"id": "l", "kind": "sir", "params": {"beta": beta, "i0": 1e-5}}], "media": [], "routes": []},
                             "grade": {"valid": ok, "score": r.choice([0.5, 0.7, round(r.random(), 4)]) if ok else 0.0}})
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / "s.jsonl"
            sp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), "utf-8")
            sysf = Path(d) / "sys.txt"
            sysf.write_text("SYSTEM 규칙", "utf-8")
            for pc in (1, 2, 3):
                code, out = run(["rft-select", "--threshold", "0.5", "--per-case", str(pc), "--system-file", str(sysf), str(sp)])
                self.assertEqual(code, 0)
                got = [json.loads(x) for x in out.splitlines()]
                want = rft.select(rows, threshold=0.5, system="SYSTEM 규칙", per_case=pc)
                self.assertEqual(got, want)
                self.assertEqual([g["messages"][2]["content"] for g in got], [w["messages"][2]["content"] for w in want])

    def test_leak_check_parity(self):
        from genesis import bench
        from genesis.plandsl import leak_check
        locked = [c["brief"] for c in bench.load_v2()[0]]
        with tempfile.TemporaryDirectory() as d:
            lf = Path(d) / "locked.json"
            lf.write_text(json.dumps(locked, ensure_ascii=False), "utf-8")
            texts = [c["brief"] for c in rft.dev_cases()]
            code, out = run(["leak-check", "--locked", str(lf)], "\n".join(texts))
            self.assertEqual((code, json.loads(out)["overlap"]), (0, 0))
            leak_check(texts, locked)
            bad = texts + [locked[5][:60] + " extra words"]
            code, out = run(["leak-check", "--locked", str(lf)], "\n".join(bad))
            self.assertEqual(code, 1)
            with self.assertRaises(Exception):
                leak_check(bad, locked)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustSandboxParity(unittest.TestCase):
    def _both(self, argv, **kw):
        import os
        import sys
        from genesis import sandbox
        out = {}
        for impl in ("python", "rust"):
            os.environ["RENAT_SANDBOX_IMPL"] = impl
            try:
                r = sandbox.run(argv, **kw)
            finally:
                os.environ.pop("RENAT_SANDBOX_IMPL", None)
            self.assertEqual(r["impl"], impl)
            out[impl] = {k: r[k] for k in ("status", "returncode", "stdout", "isolation")}
        return out

    def test_same_outcomes(self):
        import sys
        py = sys.executable
        cases = [
            ([py, "-I", "-c", "import os;print(sorted(os.environ))"], {}),                         # env -i + safe env
            ([py, "-I", "-c", "import os;print(os.path.exists('/root'), os.listdir('/'))"], {}),   # root layout
            ([py, "-I", "-c", "open('/usr/x','w')"], {}),                                          # ro /usr
            ([py, "-I", "-c", "import sys;sys.exit(3)"], {}),                                      # exit code
            ([py, "-I", "-c", "while True: pass"], {"cpu_s": 1, "timeout_s": 20}),                 # CPU rlimit
            ([py, "-I", "-c", "import time;time.sleep(30)"], {"timeout_s": 2}),                    # wall timeout
            ([py, "-I", "-c", "b=bytearray(900<<20);print('big')"], {"mem_mb": 512}),              # address space
        ]
        for argv, kw in cases:
            o = self._both(argv, **kw)
            self.assertEqual(o["python"], o["rust"], argv)


def _py_gate(plan):
    from genesis.compile import compile_plan
    from genesis.util import ContractError
    try:
        compile_plan(plan)
        return {"ok": True}
    except ContractError as e:
        return {"ok": False, "kind": "ContractError", "msg": str(e)}
    except KeyError as e:
        return {"ok": False, "kind": "KeyError", "msg": str(e)}


def _mutants(plan, r):
    import copy
    out = []
    for _ in range(4):
        p = copy.deepcopy(plan)
        k = r.randrange(7)
        if k == 0 and p.get("routes"):
            p["routes"].pop(r.randrange(len(p["routes"])))
        elif k == 1 and p.get("laws"):
            p["laws"].append(copy.deepcopy(p["laws"][0]))
        elif k == 2 and p.get("routes"):
            i = r.randrange(len(p["routes"]))
            p["routes"][i] = [p["routes"][i][0], p["routes"][i][1].split(".")[0] + ".bogus"]
        elif k == 3 and p.get("media"):
            p["media"][0]["type"] = "hologram"
        elif k == 4 and p.get("laws"):
            p["laws"][0]["mode"] = "dreamy"
        elif k == 5 and p.get("routes"):
            p["routes"].append(list(p["routes"][0]))
        elif k == 6 and p.get("sources"):
            p["sources"][0]["shape"] = "spiral"
        out.append(p)
    return out


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustPlanGateParity(unittest.TestCase):
    def test_spec_export_current(self):
        from genesis.laws import LAW_SPECS, MEDIA_SPECS, SOURCE_SHAPES
        from genesis.compile import LIMITS, SOURCE_KEYS
        d = json.loads((REPO / "rust/renat-core/plan_spec.json").read_text())
        self.assertEqual(d["laws"], {k: {"in": v["in"], "out": v["out"], "params": list(v["params"])} for k, v in LAW_SPECS.items()})
        self.assertEqual(d["media"], {k: {"in": v["in"], "out": v["out"], "kind": v["kind"]} for k, v in MEDIA_SPECS.items()})
        self.assertEqual((d["source_shapes"], d["limits"], d["source_keys"]), (list(SOURCE_SHAPES), LIMITS, sorted(SOURCE_KEYS)))

    def test_gate_matches_compile_plan_on_real_and_mutated_plans(self):
        r = random.Random(11)
        plans = []
        for f in sorted((REPO / "research/genesis/fc/t1-2026-12-10/data").glob("samples-*.jsonl")):
            for line in f.read_text("utf-8").splitlines():
                p = json.loads(line).get("plan")
                if p is not None:
                    plans.append(p)
                    plans += _mutants(p, r)
        self.assertGreater(len(plans), 500)
        code, out = run(["plan-gate"], "\n".join(json.dumps(p, ensure_ascii=False) for p in plans))
        got = [json.loads(x) for x in out.splitlines()]
        self.assertEqual(len(got), len(plans))
        bad = [(g, _py_gate(p)) for g, p in zip(got, plans) if g != _py_gate(p)]
        self.assertEqual(bad[:5], [])


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustLawSimParity(unittest.TestCase):
    def test_law_sim_matches_python_interpreter(self):
        import numpy as np
        from genesis import invent
        rng = random.Random(5)
        t = np.arange(invent.N) * invent.DT
        laws = [invent.random_law(rng) for _ in range(60)]
        us = [f(t) for f in invent.DRIVES.values()]
        inp = [json.dumps({"law": L, "u": u.tolist()}) for L in laws for u in us]
        out = [json.loads(x)["y"] for x in run(["law-sim"], "\n".join(inp))[1].splitlines()]
        py = [invent.simulate(L, u) for L in laws for u in us]
        self.assertEqual([a is None for a in py], [b is None for b in out])
        for a, b in zip(py, out):
            if a is not None:
                self.assertLess(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))), 1e-9)


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestLawCheckParity(unittest.TestCase):
    def test_law_check_fuzz(self):
        """Python check_grammar vs `renat law-check` on valid laws and random corruptions (incl. bools, floats, wrong shapes)."""
        import copy
        from genesis import invent, law_task
        r = random.Random(11)

        def js(e):
            return [js(x) for x in e] if isinstance(e, (list, tuple)) else e

        def corrupt(v, depth=0):
            if isinstance(v, list) and v and r.random() < 0.7:
                i = r.randrange(len(v))
                v[i] = corrupt(v[i], depth + 1)
                return v
            if isinstance(v, dict) and v and r.random() < 0.7:
                k = r.choice(list(v))
                v[k] = corrupt(v[k], depth + 1)
                return v
            return r.choice([True, False, None, 1, 2, 2.0, 3.0, 0, -1, 1.5, 101, "var", "tanh", [], {}, ["u"], ["var", True],
                             ["c", 100.0], ["c", -100.5], ["var", 1.0], ["sin"], rnd_value(r, 2)])

        cases = []
        for _ in range(400):
            law = invent.random_law(r)
            j = {"n": law["n"], "f": [js(f) for f in law["f"]], "out": js(law["out"]), "scale": law["scale"]}
            cases.append(copy.deepcopy(j))
            for _ in range(3):
                c = copy.deepcopy(j)
                for _ in range(r.randint(1, 3)):
                    c = corrupt(c)
                cases.append(c)
        cases += [None, 1, [], {}, {"n": True, "f": [], "out": ["u"], "scale": 1}, {"n": 2, "f": [1, 2], "out": ["u"], "scale": True}]
        # grammar v3 operators appear in some cases: rejected by v2, accepted by v3
        for c in list(cases[:200]):
            if isinstance(c, dict) and isinstance(c.get("out"), list):
                cases.append(dict(c, out=["frac", c["out"]]))
                cases.append(dict(c, out=["sign", c["out"]]))
        lines = "\n".join(json.dumps(c) for c in cases)
        code3, out3 = run(["law-check", "--v3"], lines)
        self.assertEqual(code3, 0)
        self.assertEqual([json.loads(l)["error"] for l in out3.splitlines()], [law_task.check_grammar(c, law_task.OPS1_V3) for c in cases])
        code, out = run(["law-check"], lines)
        self.assertEqual(code, 0)
        got = [json.loads(l)["error"] for l in out.splitlines()]
        want = [law_task.check_grammar(c) for c in cases]
        self.assertEqual(len(got), len(want))
        mism = [(c, a, b) for c, a, b in zip(cases, want, got) if a != b]
        self.assertEqual(mism[:3], [])
        self.assertGreater(sum(w is None for w in want), 300)
        self.assertGreater(sum(w is not None for w in want), 300)


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestLawSimExtendedOps(unittest.TestCase):
    def test_extended_unary_ops_parity(self):
        """Candidate operators (frac, sign, gauss, step): Rust law-sim equals the Python interpreter."""
        import numpy as np
        from genesis import invent
        r = random.Random(5)
        old = list(invent.GEN_OPS1)
        invent.GEN_OPS1[:] = invent.OPS1 + invent.OPS1_EXT
        try:
            t = np.arange(invent.N) * invent.DT
            n_cmp = 0
            for _ in range(60):
                law = invent.random_law(r)
                py = {k: invent.simulate(law, f(t)) for k, f in invent.DRIVES.items()}
                rs = invent._sim_all(law, t)
                for k in py:
                    self.assertEqual(py[k] is None, rs[k] is None)
                    if py[k] is not None:
                        self.assertLess(float(np.max(np.abs(py[k] - rs[k]))), 1e-6)
                        n_cmp += 1
            self.assertGreater(n_cmp, 50)
        finally:
            invent.GEN_OPS1[:] = old
