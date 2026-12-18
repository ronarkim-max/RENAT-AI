"""Grammar v4 (P2 stage 1, 12-18): gauss and step opened in the Python task grammar; the Rust executor is unchanged.

1. v2/v3 behaviour is unchanged (ops lists, system prompts, check_grammar on v3-only laws).
2. v4 check_grammar admits gauss/step only in version 4.
3. Parity: the Python reference interpreter (invent.simulate, pure numpy) equals Rust `renat law-sim` on random v4
   laws that are forced to contain gauss and step, under the four DRIVES; accept/stage and categories also agree.
Rust part skipped when the binary is not built (cargo build --release --manifest-path rust/renat-core/Cargo.toml).
"""
import json
import random
import unittest
from pathlib import Path

import numpy as np

from genesis import invent, law_task

BIN = Path(__file__).resolve().parent.parent / "rust" / "renat-core" / "target" / "release" / "renat"


def _js(e):
    return [_js(x) if isinstance(x, tuple) else x for x in e]


def _has(e, ops):
    return isinstance(e, tuple) and (e[0] in ops or any(_has(x, ops) for x in e[1:]))


def random_v4_law(r, need=("gauss", "step")):
    """random_law with the v4 generator; resampled until every operator in `need` occurs somewhere."""
    old = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.ops_for(4)
    try:
        while True:
            L = invent.random_law(r)
            exprs = list(L["f"]) + [L["out"]]
            if all(any(_has(e, {op}) for e in exprs) for op in need):
                return L
    finally:
        invent.GEN_OPS1[:] = old


class TestGrammarV4(unittest.TestCase):
    def test_v2_v3_unchanged(self):
        self.assertEqual(law_task.ops_for(2), ["sin", "tanh", "neg", "sq", "abs"])
        self.assertEqual(law_task.ops_for(3), ["sin", "tanh", "neg", "sq", "abs", "frac", "sign"])
        self.assertIs(law_task.system_for(2), law_task.SYSTEM)
        self.assertIs(law_task.system_for(3), law_task.SYSTEM_V3)
        self.assertEqual(law_task.ops_for(4), law_task.OPS1_V3 + ["gauss", "step"])
        self.assertIn("gauss(x) = exp(-x^2)", law_task.system_for(4))

    def test_check_grammar_versions(self):
        r = random.Random(11)
        for _ in range(200):
            L = random_v4_law(r, need=("gauss",)) if r.random() < 0.5 else random_v4_law(r, need=("step",))
            j = {"n": L["n"], "f": [_js(f) for f in L["f"]], "out": _js(L["out"]), "scale": L["scale"]}
            self.assertIsNone(law_task.check_grammar(j, law_task.ops_for(4)))
            self.assertIsNotNone(law_task.check_grammar(j, law_task.ops_for(3)))
            self.assertIsNotNone(law_task.check_grammar(j))
        # v3 laws remain valid in v4 (v4 is a superset)
        old = list(invent.GEN_OPS1); invent.GEN_OPS1[:] = law_task.ops_for(3)
        try:
            for _ in range(100):
                L = invent.random_law(r)
                j = {"n": L["n"], "f": [_js(f) for f in L["f"]], "out": _js(L["out"]), "scale": L["scale"]}
                self.assertEqual(law_task.check_grammar(j, law_task.ops_for(3)), law_task.check_grammar(j, law_task.ops_for(4)))
        finally:
            invent.GEN_OPS1[:] = old

    def test_gbnf_v4_lists_new_ops(self):
        g = law_task.gbnf(law_task.ops_for(4))
        self.assertIn('"\\"gauss\\""', g); self.assertIn('"\\"step\\""', g)
        self.assertNotIn("gauss", law_task.gbnf(law_task.ops_for(3)))

    def test_op_semantics_python(self):
        x = np.array([-np.inf, -2.0, -0.0, 0.0, 1e-300, 0.5, 3.0, np.nan])
        g = invent._OP1_FN["gauss"](x); s = invent._OP1_FN["step"](x)
        self.assertTrue(np.allclose(g[:-1], np.exp(-x[:-1] ** 2)) and np.isnan(g[-1]))
        self.assertEqual(s.tolist(), [0, 0, 0, 0, 1, 1, 1, 0])  # step(0) = 0, step(NaN) = 0
        self.assertEqual(invent._OP1_FN["step"](float("nan")), 0.0)
        self.assertEqual(invent._OP1_FN["step"](0.0), 0.0)


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestV4RustParity(unittest.TestCase):
    N_LAWS = 120

    def test_law_sim_parity_random_v4(self):
        """Python reference (invent.simulate) vs Rust law-sim on random v4 laws containing gauss AND step."""
        r = random.Random(20261218)
        t = np.arange(invent.N) * invent.DT
        worst, both_none, compared = 0.0, 0, 0
        for _ in range(self.N_LAWS):
            L = random_v4_law(r)
            py = {k: invent.simulate(L, f(t)) for k, f in invent.DRIVES.items()}
            rs = invent._sim_all(L, t)
            for k in invent.DRIVES:
                self.assertEqual(py[k] is None, rs[k] is None, (k, L))
                if py[k] is None:
                    both_none += 1
                    continue
                compared += 1
                worst = max(worst, float(np.max(np.abs(py[k] - rs[k]))))
        self.assertGreater(compared, self.N_LAWS)  # most trajectories are finite
        self.assertLess(worst, 1e-9, worst)
        print(json.dumps({"v4_parity_laws": self.N_LAWS, "trajectories_compared": compared, "both_diverged": both_none,
                          "max_abs_diff": worst}))

    def test_diagnose_categories_parity_v4(self):
        """Whole oracle path (accept stage + descriptor + categories): Rust-backed diagnose vs pure-Python path."""
        r = random.Random(7)
        t = np.arange(invent.N) * invent.DT
        agree = 0
        for _ in range(40):
            L = random_v4_law(r)
            d_rust = invent.diagnose(L)
            saved = invent._RUST
            invent._RUST = False  # force the Python interpreter
            try:
                d_py = invent.diagnose(L)
            finally:
                invent._RUST = saved
            self.assertEqual(d_rust["stage"], d_py["stage"], L)
            if d_rust["accept"]:
                self.assertLess(float(np.max(np.abs(np.array(d_rust["desc"]) - np.array(d_py["desc"])))), 1e-6)
                self.assertEqual(law_task.categories(d_rust["desc"]), law_task.categories(d_py["desc"]))
            agree += 1
        self.assertEqual(agree, 40)


if __name__ == "__main__":
    unittest.main()
