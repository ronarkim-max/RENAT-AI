"""Research branch rust-newops-2026-12-18: operator set v5 (plog, pdiv) — class (iii) candidates, NOT adopted.
Fast checks; the full 500-law-per-version run is scripts/laws/rust_newops_check.py (RUST-NEWOPS.md)."""
import json
import random
import subprocess
import unittest
from pathlib import Path

import numpy as np

from genesis import invent, law_task

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "rust" / "renat-core" / "target" / "release" / "renat"


def run(args, stdin):
    p = subprocess.run([str(BIN), *args], input=stdin.encode(), capture_output=True)
    return p.returncode, p.stdout.decode(), p.stderr.decode()


class _V5:
    def __enter__(self):
        self.old = (list(invent.GEN_OPS1), list(invent.GEN_OPS2), invent.OPSET)
        invent.GEN_OPS1[:] = law_task.OPS1_V5
        invent.GEN_OPS2[:] = law_task.OPS2_V5
        invent.OPSET = 5

    def __exit__(self, *a):
        invent.GEN_OPS1[:], invent.GEN_OPS2[:], invent.OPSET = self.old


class TestV5Python(unittest.TestCase):
    def test_default_is_legacy(self):
        self.assertEqual(invent.OPSET, 4)
        self.assertEqual(invent.GEN_OPS2, invent.OPS2)
        law = {"n": 2, "f": [["sub", ["mul", ["c", 1.0], ["tanh", ["pdiv", ["u"], ["var", 0]]]], ["mul", ["c", 1.0], ["var", i]]] for i in range(2)],
               "out": ["var", 0], "scale": 1.0}
        with self.assertRaises(KeyError):
            invent.simulate(law, np.full(invent.N, 0.5))
        self.assertIsNotNone(law_task.check_grammar(law, law_task.OPS1_V4))
        self.assertIsNone(law_task.check_grammar(law, law_task.OPS1_V5, law_task.OPS2_V5))

    def test_legacy_generator_stream_unchanged(self):
        r1, r2 = random.Random(3), random.Random(3)
        a = [invent.random_law(r1) for _ in range(50)]
        b = [invent.random_law(r2) for _ in range(50)]
        self.assertEqual(a, b)
        self.assertFalse(any(k in json.dumps(a) for k in ("plog", "pdiv")))

    def test_semantics(self):
        with _V5():
            self.assertEqual(invent.ev(("pdiv", ("c", 3.0), ("c", -2.0)), [], 0.0), 1.0)
            self.assertAlmostEqual(float(invent.ev(("plog", ("c", -(np.e - 1))), [], 0.0)), 1.0, places=15)
            self.assertEqual(invent.to_py(("pdiv", ("u",), ("var", 0))), "(u / (1.0 + abs(s[0])))")
            self.assertEqual(invent.to_py(("plog", ("u",))), "math.log1p(abs(u))")


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestV5Rust(unittest.TestCase):
    def test_parity_v5(self):
        with _V5():
            r = random.Random(20261221)
            t = np.arange(invent.N) * invent.DT
            n_cmp = n_new = 0
            for _ in range(60):
                law = json.loads(json.dumps(invent.random_law(r)))
                n_new += any(k in json.dumps(law) for k in ("plog", "pdiv"))
                rs = invent._sim_all(law, t)
                for k, f in invent.DRIVES.items():
                    py = invent.simulate(law, f(t))
                    self.assertEqual(py is None, rs[k] is None)
                    if py is not None:
                        self.assertLess(float(np.max(np.abs(py - rs[k]))), 1e-3)  # jump ops (frac/sign/step) can flip on a last-ulp diff
                        n_cmp += 1
            self.assertGreater(n_cmp, 150)
            self.assertGreater(n_new, 20)
        invent._rust_proc()  # back to a legacy process
        self.assertEqual(invent._PROC_OPSET, 4)

    def test_legacy_rejects_new_ops(self):
        law = {"n": 1, "f": [["mul", ["c", 0.0], ["var", 0]]], "out": ["plog", ["u"]], "scale": 1.0}
        code, out, err = run(["law-sim"], json.dumps({"law": law, "u": [1.0]}) + "\n")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("unknown op plog", err)
        code, out, _ = run(["law-sim", "--opset", "5"], json.dumps({"law": law, "u": [1.0]}) + "\n")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["y"], [float(np.log1p(1.0))])

    def test_v5_total_on_malformed(self):
        bad = ["{x", json.dumps({"law": {"n": 1, "f": [["pdiv", ["u"]]], "out": ["u"], "scale": 1}, "u": [1.0]}),
               json.dumps({"law": {"n": 1, "f": [["u"]], "out": ["var", 3], "scale": 1}, "u": [1.0]}),
               json.dumps({"law": {"n": 1, "f": [["u"]], "out": ["u"], "scale": 1}, "u_refs": ["missing"]})]
        good = json.dumps({"law": {"n": 1, "f": [["u"]], "out": ["pdiv", ["var", 0], ["u"]], "scale": 1}, "u": [1.0]})
        code, out, _ = run(["law-sim", "--opset", "5"], "\n".join(bad + [good]) + "\n")
        rows = [json.loads(l) for l in out.splitlines()]
        self.assertEqual(code, 0)
        self.assertTrue(all("error" in r for r in rows[:4]))
        self.assertEqual(rows[4]["y"], [(0.1 + 0.01 * 1.0) / 2.0])

    def test_law_check_v4_v5_match_python(self):
        r = random.Random(9)
        cases = []
        for v in (4, 5):
            old = (list(invent.GEN_OPS1), list(invent.GEN_OPS2))
            invent.GEN_OPS1[:], invent.GEN_OPS2[:] = law_task.ops_for(v), law_task.ops2_for(v)
            try:
                for _ in range(60):
                    L = json.loads(json.dumps(invent.random_law(r)))
                    cases.append(L)
                    c = json.loads(json.dumps(L))
                    c["out"] = r.choice([["pdiv", ["u"]], ["plog", ["u"], ["u"]], ["pdiv", ["u"], ["var", 5]], ["plog", ["c", 1e3]], ["gauss", ["u"]]])
                    cases.append(c)
            finally:
                invent.GEN_OPS1[:], invent.GEN_OPS2[:] = old
        lines = "\n".join(json.dumps(c) for c in cases) + "\n"
        for v, flag in ((2, []), (3, ["--v3"]), (4, ["--v4"]), (5, ["--v5"])):
            _, out, _ = run(["law-check", *flag], lines)
            self.assertEqual([json.loads(l)["error"] for l in out.splitlines()],
                             [law_task.check_grammar(c, law_task.ops_for(v), law_task.ops2_for(v)) for c in cases], v)


if __name__ == "__main__":
    unittest.main()
