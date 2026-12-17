"""Synthetic, no E1 sets, no trained weights and no final evaluation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from genesis import invent
from scripts.laws import e1_stats as stats


def panel(n=8, seeds=(1,), name="dev_sub"):
    return [dict(set=name, arm=arm, combo=[str(i)]*6, tseed=t, sseed=s,
                 t1e=False, hit=arm != "A", s=.2, sims=1)
            for arm in "ABC" for i in range(n) for t in seeds for s in range(5)]


class Crosscheck(unittest.TestCase):
    def test_dev_never_qualifies(self):
        with tempfile.TemporaryDirectory() as td:
            source, out = Path(td)/"data", Path(td)/"report"
            source.write_text("".join(json.dumps(x)+"\n" for x in panel()))
            with contextlib.redirect_stdout(io.StringIO()):
                stats.report(source, "dev_sub", out)
            v = json.loads(out.read_text())["T3"]["primary"]["B-A"]
            self.assertEqual(v["delta_pp"], 100)
            self.assertIsNone(v["GO_1to4"])

    def test_bad_panels(self):
        r = panel()
        for bad in [r+r[:1], r[:-5], r[1:], [dict(r[0], hit="false")]+r[1:],
                    [x for x in r if x["sseed"] != 0 or x["combo"][0] != "0"]]:
            with self.assertRaises(ValueError):
                stats.table(bad, "dev_sub")

    def test_final_shape_and_t1e_budget_on_fabricated_labels(self):
        rows = panel(114, (2, 3, 4), "final")
        self.assertEqual(len(stats.table(rows, "final")["A"]), 114)
        for data in (rows[:1710], rows[1:], [x for x in rows if x["tseed"] != 2]):
            with self.assertRaises(ValueError):
                stats.table(data, "final")
        for x in rows:
            x.update(t1e=True, sims=0, score_sims=10)
        self.assertEqual(len(stats.table(rows, "final", True)["B"]), 114)
        rows[2]["score_sims"] = 9
        with self.assertRaises(ValueError):
            stats.table(rows, "final", True)

    def test_sign_flip_against_independent_exact_enumeration(self):
        from itertools import product
        d = np.array([.1, .3, -.1, .2, .0])
        exact = sum(sum(x) >= 5 for x in product(*[(n, -n) for n in [1,3,-1,2,0]]))/32
        self.assertEqual(stats.perm_test(d), exact)

    def test_python_horizon(self):
        # The state grows slowly enough to look stable at 600 steps.
        law = dict(n=2, scale=1., out=("var", 0), f=[("var", 0), ("c", 0.)])
        with patch.object(invent, "_RUST", False):
            y = invent.simulate(law, np.ones(invent.N))
            np.testing.assert_allclose(y, .1 * 1.01**np.arange(1, invent.N+1))
            self.assertLess(y.max(), 1e4)
            self.assertFalse(invent.stable_long(law))
            law["f"][0] = ("c", 0.)
            self.assertEqual(len(invent.simulate(law, np.ones(2400))), 2400)
            self.assertTrue(invent.stable_long(law))

    def test_response_fields_handle_constants_and_scale(self):
        from genesis.compose import response_features
        law = dict(n=2, scale=3., out=("var", 1), f=[("u",), ("c", .5)])
        before = np.array([[1., 2., 0.], [4., 3., 1.]])
        np.testing.assert_array_equal(response_features(law, before), [[0,1.5,2], [3,1.5,3]])
        for bad in [[], [[1, 2]], [[1, 2, np.nan]]]:
            with self.assertRaises(ValueError):
                response_features(law, bad)

    def test_unseen_between_linear_probes(self):
        from genesis import compose
        from scripts.laws.response_check import parent
        u = ("u",)
        bend = ("mul", ("mul", u, ("sub", u, ("c", .5))), ("sub", u, ("c", 1.)))
        a, b = [parent((op, u, bend), 6.) for op in ("add", "sub")]
        np.testing.assert_array_equal(compose.linear(a), compose.linear(b))
        x = [[0,0,.25]]
        self.assertFalse(np.array_equal(compose.response_features(a,x), compose.response_features(b,x)))

    def test_random_stream_crosses_block_boundary(self):
        d = np.linspace(-.5,.55,37)
        signs = np.random.default_rng(7).choice([1.,-1.], (6201,len(d)))
        old = float(((signs*d).mean(1) >= d.mean()-1e-12).mean())
        self.assertEqual(stats.perm_test(d, 6201, 7), old)

    def test_exact_crosses_block_boundary(self):
        self.assertEqual(stats.perm_test([1.]*12), 1/4096)

    def test_decision_uses_unrounded_effect(self):
        # Synthetic small table exercising arithmetic only, not an E1 panel.
        T = {a: {(str(i),): {j: [value] for j in range(3)} for i in range(8)}
             for a, value in [("A", .2), ("B", .29999)]}
        v = stats.compare(T, "B", "A", .975, decision=True)
        self.assertEqual(v["delta_pp"], 10.)
        self.assertFalse(v["passes_1_3_4"])
