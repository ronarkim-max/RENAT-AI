import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_options as net
from scripts import av_quartet as score
from scripts.av_options_eval import oracle
from scripts.av_options_train import train, load


class CandidateSets(unittest.TestCase):
    def test_counterfactual_inputs_and_isolation(self):
        catalogue = score.catalogue()
        self.assertEqual(len(catalogue), score.LIMIT)
        self.assertEqual(len({t.tobytes() for _, q in catalogue for t in q}), 4*score.LIMIT)
        f, pcm, truth = score.render(score.PILOT)
        self.assertEqual(len(set(map(tuple, truth[:, 7:]))), 4)
        x = score.context(f, pcm[0, :7])
        for a in pcm:
            np.testing.assert_array_equal(a[:7], pcm[0, :7])
            np.testing.assert_array_equal(score.context(f, a[:7]), x)
        with self.assertRaises(ValueError):
            score.context(f, pcm[0])
        np.testing.assert_array_equal(oracle(x[None])[0], truth[:, 7:])

    def test_assignment_gradient_and_order(self):
        x, y = score.batch(score.PILOT, 5)
        model = net.Options(17)
        rng = np.random.default_rng(23)
        loss, grads = model.forward(x, y)
        changed, other = model.forward(x, y[:, [2, 3, 1, 0]])
        self.assertAlmostEqual(loss, changed)
        for key, tensor in model.heads.p.items():
            np.testing.assert_allclose(grads[key], other[key], atol=1e-12)
            d = rng.normal(size=tensor.shape)
            saved = tensor.copy()
            tensor[:] = saved+1e-6*d
            hi = model.forward(x, y)[0]
            tensor[:] = saved-1e-6*d
            lo = model.forward(x, y)[0]
            tensor[:] = saved
            self.assertAlmostEqual((hi-lo)/2e-6, float((grads[key]*d).sum()), places=5)

    def test_no_cherry_picking_per_sound(self):
        # Every column contains the four classes. Swapping only one column must
        # incur a penalty, because one head must explain the whole sequence.
        y = np.repeat(np.arange(4)[None, :, None], 9, axis=2)
        logits = np.eye(4)[y]*10
        mixed = y.copy()
        mixed[0, :, 4] = [1, 2, 3, 0]
        self.assertLess(net.assign(logits, y)[0], .01)
        self.assertGreater(net.assign(logits, mixed)[0], 1.)

    def test_budget_contradiction_and_excluded_queries(self):
        _, truth = score.batch(score.PILOT, 3)
        for options in truth:
            for target in options:
                reads = []
                def read(i):
                    self.assertNotIn(i, reads)
                    reads.append(i)
                    return int(target[i])
                self.assertIsNone(net.resolve(options, read, budget=0).answers)
                result = net.resolve(options, read, budget=3)
                self.assertEqual(result.status, "agreed")
                self.assertEqual(tuple(reads), result.observations)
                self.assertLessEqual(len(reads), 3)
                expected = target.copy()
                expected[reads] = -1
                np.testing.assert_array_equal(result.answers, expected)
        bad = np.zeros((4, 9), int)
        bad[0, 0] = 1
        self.assertEqual(net.resolve(bad, lambda _: 2, budget=1).status, "contradiction")
        self.assertEqual(net.resolve(bad, lambda _: None, budget=1).status, "unusable")

    def test_resume_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"options"
            result = train(path, 29, 16, 4)
            self.assertTrue(result["resume_equal"])
            self.assertEqual(load(path)[0].heads.step, 4)
            with self.assertRaises(FileExistsError):
                train(path, 29, 16, 4)
