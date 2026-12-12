import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis.av_options import Options, resolve
from scripts import av_extend as ext, av_repeat as repeat, av_unlisted as novel


class IsolatedExtension(unittest.TestCase):
    def test_one_unexplained_sequence_and_ambiguous_fail_closed(self):
        model = Options(12)
        x = np.zeros((1, 9, 12))
        truth = np.repeat(np.arange(4)[None, :, None], 9, axis=2)
        model.forward = lambda _: np.eye(4)[truth]
        extra = np.arange(9)[None, None] % 4
        y = np.concatenate([truth[:, :2], extra, truth[:, 2:]], axis=1)
        np.testing.assert_array_equal(ext.unaccounted(model, x, y), extra[:, 0])
        broken = y.copy()
        broken[:, 1] = extra[:, 0]
        with self.assertRaises(ValueError):
            ext.unaccounted(model, x, broken)
        with self.assertRaises(ValueError):
            ext.unaccounted(model, x, y[:, :-1])

    def test_unchanged_parent_and_frozen_matrix(self):
        base = Options(10)
        base.heads.meta = dict(seed=10)
        digest = base.heads.param_hash()
        x, labels = novel.batch(ext.START, 2)
        with TemporaryDirectory() as td:
            path = Path(td)/"frozen"
            report = ext.train(base, path, "frozen", (x, labels[:, 4]), 2, 5)
            child = ext.load(path, base, "frozen")
            self.assertTrue(report["resume_equal"])
            self.assertEqual(digest, base.heads.param_hash())
            for k in ("W1", "b1"):
                np.testing.assert_array_equal(base.heads.p[k], child.extra.p[k])
                self.assertFalse(np.shares_memory(base.heads.p[k], child.extra.p[k]))
            with self.assertRaises(ValueError):
                ext.load(path, base, "warm")
            base.heads.p["W2"][0, 0] += 1.
            with self.assertRaises(ValueError):
                ext.load(path, base, "frozen")

    def test_unlisted_controls_and_coverage_are_independent(self):
        x, labels = novel.batch(ext.START, 8)
        self.assertEqual(labels.shape, (8, 7, 9))
        for q in labels:
            self.assertEqual(len({tuple(row) for row in q}), 7)
            self.assertEqual(np.sum(q[0] != q[5]), 1)
        selected, n = repeat.cover(x, 4)
        self.assertEqual(len(set(selected)), 4)
        self.assertTrue(0 < n <= 36)
        with self.assertRaises(ValueError):
            repeat.cover(x, 9)
        with self.assertRaises(ValueError):
            ext.training_pool(Options(0), 129)

    def test_fifth_option_and_queried_symbols(self):
        _, y = novel.item(ext.START)
        for target in y[:5]:
            answer = resolve(y[:5], lambda i: int(target[i]), budget=4)
            self.assertEqual(answer.status, "agreed")
            mask = answer.answers != -1
            np.testing.assert_array_equal(answer.answers[mask], target[mask])
        with self.assertRaises(ValueError):
            resolve(np.zeros((0, 9), int), lambda i: 3, budget=1)
