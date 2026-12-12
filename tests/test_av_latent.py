import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis.av_latent import Pair, features, decide, REJECT, RADIUS
from scripts.av_pair_train import train
from scripts.av_pair_eval import load


class TemporalContrast(unittest.TestCase):
    def test_two_tower_gradient(self):
        rng = np.random.default_rng(77)
        v, a = rng.normal(size=(2, 48, 3)), rng.normal(size=(2, 48, 4))
        labels = np.array([RADIUS+3, REJECT])
        model = Pair(23)
        _, dv, da = model.forward(v, a, labels)
        for tower, grad in [(model.video, dv), (model.audio, da)]:
            for name, param in tower.p.items():
                d = rng.normal(size=param.shape)
                original = param.copy()
                param[:] = original + 1e-6*d
                hi = model.forward(v, a, labels)[0]
                param[:] = original - 1e-6*d
                lo = model.forward(v, a, labels)[0]
                param[:] = original
                self.assertAlmostEqual((hi-lo)/2e-6, float((grad[name]*d).sum()), places=5)

    def test_signed_offsets_and_abstention(self):
        scores = np.zeros(REJECT)
        for lag in (-7, -1, 0, 1, 7):
            scores.fill(0)
            scores[lag+RADIUS] = .85
            self.assertEqual(decide(scores), lag)
            scores[lag+RADIUS+1] = .83
            self.assertIsNone(decide(scores))
        scores.fill(0)
        scores[-1] = 1
        self.assertIsNone(decide(scores))
        with self.assertRaises(ValueError):
            decide(np.full(REJECT, np.nan))

    def test_clock_polarity_and_missing_stream(self):
        rng = np.random.default_rng(99)
        v = rng.integers(0, 256, size=(51, 4, 8), dtype=np.uint8)
        a = rng.normal(size=50*22050//24)
        x, y = features(v, a)
        self.assertEqual(x.shape, (50, 3))
        np.testing.assert_allclose(y, features(v, np.stack([a, -a], 1))[1])
        self.assertIsNone(decide(Pair(2).forward(x[None], np.zeros_like(y[None]))[0]))
        with self.assertRaises(ValueError):
            features(v[:10], a)
        with self.assertRaises(ValueError):
            features(v.astype(float) * np.nan, a)

    def test_save_resume_and_wrong_modality(self):
        with TemporaryDirectory() as td:
            folder = Path(td) / "run"
            run = train(folder, 16, 3, 5, "hard")
            pair, _ = load(folder)
            self.assertTrue(run["resume_equal"])
            self.assertEqual(pair.video.step, 3)
            with self.assertRaises(FileExistsError):
                train(folder, 16, 3, 5, "hard")
            (folder / "video.npz").write_bytes((folder / "audio.npz").read_bytes())
            with self.assertRaises(ValueError):
                load(folder)

