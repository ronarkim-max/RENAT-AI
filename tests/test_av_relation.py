import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_relation as net
from genesis.av_latent import RADIUS
from scripts import av_texture
from scripts.av_relation_eval import decode, observed
from scripts.av_relation_train import load, train
from scripts.av_table_study import trial


class LatentIntervals(unittest.TestCase):
    def test_marginal_derivative_and_uniform_loss(self):
        rng = np.random.default_rng(7)
        y = net.targets(rng.random((2, 45, 4)))
        x = rng.normal(size=(2, 4, 45-2*RADIUS, 4))
        for t in (.08, .008):
            loss, grad, q = net.marginal(x, y, t)
            self.assertTrue(np.isfinite(loss))
            np.testing.assert_allclose(q.sum(-1), 1.)
            np.testing.assert_allclose(grad.sum(-1), 0., atol=1e-13)
            d = rng.normal(size=x.shape)
            hi = net.marginal(x+1e-6*d, y, t)[0]
            lo = net.marginal(x-1e-6*d, y, t)[0]
            self.assertAlmostEqual((hi-lo)/2e-6, float((d*grad).sum()), places=6)
            uniform, _, p = net.marginal(np.zeros_like(x), y, t)
            self.assertAlmostEqual(uniform, np.log(4))
            np.testing.assert_allclose(p, .25)
        with self.assertRaises(ValueError):
            net.marginal(x, y, 0.)

    def test_nonwrapping_and_signed_lag(self):
        rng = np.random.default_rng(51)
        y = net.targets(rng.random((2, 80, 4)))
        for lag in (-8, -7, 0, 6, 8):
            at = y[:, RADIUS+lag]
            logp = net.log_probs(at[:, None]*10)
            score = net.likelihood(logp, y)
            np.testing.assert_array_equal(score.argmax(-1), RADIUS+lag)
        with self.assertRaises(ValueError):
            net.likelihood(logp, y[:, :-1])
        with self.assertRaises(ValueError):
            net.targets(np.zeros((1, 90, 4)))

    def test_separation_of_video_and_audio_context(self):
        f, pcm, _ = av_texture.render(11, turns=True, synchronous=True, dwell=3)
        mask = np.zeros(av_texture.N, dtype=bool)
        mask[28:52] = True
        poisoned = pcm[0].reshape(av_texture.N, -1).copy()
        poisoned[mask] = np.nan
        a = observed(f, pcm[0], mask)
        b = observed(f, poisoned.ravel(), mask)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        v, visible, gap, _ = a
        m = net.Relation(41)
        base = decode(m, v, visible, gap)[0]
        other = decode(m, v, (visible+1) % 4, gap)[0]
        self.assertEqual(base[1], other[1])
        np.testing.assert_array_equal(base[0], other[0])
        with self.assertRaises(ValueError):
            observed(f, pcm[0], ~mask)
        with self.assertRaises(ValueError):
            net.observations((v * np.nan)[None])

    def test_resume_and_identity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"repeat"
            report = train(folder, 4, 16, 3)
            self.assertTrue(report["resume_equal"])
            self.assertEqual(report["n_params"], 397)
            model, seed = load(folder)
            self.assertEqual(seed, 4)
            self.assertEqual(model.clock.step, model.symbol.step)
            with self.assertRaises(FileExistsError):
                train(folder, 4, 16, 3)
            (folder/"symbol.npz").write_bytes((folder/"clock.npz").read_bytes())
            with self.assertRaises(ValueError):
                load(folder)

    @unittest.skipUnless(os.environ.get("RENAT_TABLE_DIR"), "offline Table checkout required")
    def test_offline_table_round_trip(self):
        # An untrained model is sufficient for transport tests. Score requested
        # values and preservation here, quality separately on new examples.
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"case"
            model = net.Relation(17)
            result = trial(model, output, 92250, 2, "context")
            self.assertEqual(result["heard_as_requested"], 24)
            self.assertEqual(result["intact_correct"], 120)
            self.assertEqual(result["outside"], 0)
            self.assertTrue(result["undo"] and result["redo"] and result["reopened"])
            with self.assertRaises(FileExistsError):
                trial(model, output, 92250, 2, "video")
