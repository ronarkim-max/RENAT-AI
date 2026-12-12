import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_compose as net
from scripts import av_score as score
from scripts.av_compose_train import train, load
from scripts.av_compose_eval import paths, formula
from scripts.av_relation_train import load as load_relation


class CompositionalScores(unittest.TestCase):
    def test_no_overlap_no_missing_audio_and_full_grid(self):
        registered = {t.tobytes() for t in score.catalogue()[:score.TRAIN]}
        self.assertEqual(len(registered), score.TRAIN)
        for family in ("cycle", "xor"):
            test = score.catalogue(family)[score.DEV:score.DEV+512]
            self.assertFalse(registered & {t.tobytes() for t in test})
            frames, sound, indices = score.render(score.PILOT, family=family)
            self.assertEqual(len(set(map(tuple, indices))), 16)
            a, b = score.observe(frames, sound[:7])
            sound[7:] = np.nan
            c, d = score.observe(frames, sound[:7])
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
            with self.assertRaises(ValueError):
                score.observe(frames, sound)

    def test_rule_control_and_presentation_order(self):
        for family in ("cycle", "xor"):
            v, a, y, indices = score.batch(score.PILOT, 13, family=family)
            correct = net.path_scores(np.eye(4)[indices]).argmax(-1)
            np.testing.assert_array_equal(formula(paths(a, correct), family), y)
            model = net.Composer(13)
            baseline = model.forward(v, a)[0]
            rng = np.random.default_rng(371)
            s = rng.permutation(7)
            q = rng.permutation(9)
            reordered = np.concatenate([v[:, s], v[:, q+7]], axis=1)
            out = model.forward(reordered, a[:, s])[0]
            np.testing.assert_allclose(out, baseline[:, q], atol=1e-12)

    def test_key_and_composition_gradients(self):
        rng = np.random.default_rng(22)
        for shared in (False, True):
            v, a, y, _ = score.batch(score.PILOT, 4, four=shared)
            model = net.Composer(23, shared=shared)
            _, dk, dm = model.forward(v, a, y)
            for tower, grad in ((model.key, dk), (model.mix, dm)):
                for key, x in tower.p.items():
                    direction = rng.normal(size=x.shape)
                    old = x.copy()
                    x[:] = old + 1e-6*direction
                    high = model.forward(v, a, y)[0]
                    x[:] = old - 1e-6*direction
                    low = model.forward(v, a, y)[0]
                    x[:] = old
                    self.assertAlmostEqual((high-low)/2e-6, float((direction*grad[key]).sum()), places=5)

    def test_training_provenance_and_independent_restoration(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"composer"
            result = train(path, 5, 16, 3)
            self.assertTrue(result["resume_equal"])
            self.assertEqual(result["n_params"], 888)
            self.assertEqual(load(path)[0].key.step, 3)
            with self.assertRaises(ValueError):
                load_relation(path)
            with self.assertRaises(FileExistsError):
                train(path, 5, 16, 3)

    def test_shared_channels_and_cross_architecture_guard(self):
        v, a, _, _ = score.batch(score.PILOT, 5, material="stroke", four=True)
        model = net.Composer(13, shared=True)
        out, attention = model.forward(v, a)
        for p in ([1, 2, 3, 0], [0, 2, 1, 3], [3, 2, 1, 0]):
            changed, routes = model.forward(v[..., p], a)
            np.testing.assert_allclose(out, changed, atol=1e-12)
            np.testing.assert_allclose(attention, routes, atol=1e-12)
        with self.assertRaises(ValueError):
            net.Composer(13).forward(v, a)
        with TemporaryDirectory() as td:
            path = Path(td)/"shared"
            self.assertEqual(train(path, 7, 16, 3, shared=True)["n_params"], 845)
            self.assertTrue(load(path)[0].shared)
