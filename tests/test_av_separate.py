import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_separate as sep
from scripts import av_separate_train as train, av_stems, av_wave_eval as dev


class OrderedWaveforms(unittest.TestCase):
    def test_overlap_add_edges_and_tail(self):
        rng = np.random.default_rng(19)
        for n in (1024, 1025, 4095, 66150):
            a = rng.normal(size=n)
            np.testing.assert_allclose(sep.istft(sep.stft(a), n), a, rtol=0, atol=2e-14)

    def test_order_and_consistency(self):
        v, x, s = av_stems.scene(300041)
        m = sep.Separator(3)
        y = m.separate(v, x)
        np.testing.assert_array_equal(s.sum(0), x)
        np.testing.assert_allclose(y.sum(0), x, atol=1e-14)
        np.testing.assert_allclose(m.separate(v[::-1], x), y[::-1], atol=1e-14)
        np.testing.assert_allclose(m.separate(v, -x), -y, atol=1e-14)

    def test_no_evidence(self):
        v, x, _ = av_stems.scene(300042, "same-video")
        m = sep.Separator(3)
        np.testing.assert_allclose(m.separate(v, x), np.stack([x/2, x/2]), atol=1e-14)
        np.testing.assert_array_equal(m.separate(v, x*0), np.zeros((2, len(x))))

    def test_validate_clocks_signal_and_target(self):
        v, x, s = av_stems.scene(300043)
        m = sep.Separator(3)
        for u, a in ((v[:, :-5], x), (v, s), (v[:1], x), (v, x[:800])):
            with self.assertRaises(ValueError):
                m.separate(u, a)
        v[0, 30, 2, 0] = np.nan
        with self.assertRaises(ValueError):
            m.separate(v, x)
        with self.assertRaises(ValueError):
            dev.scores(s, s*0)
        with self.assertRaises(ValueError):
            dev.one(av_stems.START, "modal", [], {})
        with self.assertRaises(ValueError):
            train.data(None, av_stems.LIMIT-av_stems.START+1)

    def test_loss_gradient_including_cosine_and_source_order(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(3, 2, 7, 3*len(sep.OFFSETS)))
        a = sep.unit(rng.normal(size=(3, 7, 4)), -2)[0]
        target = rng.random((3, 2, 7, 4))
        target /= target.sum((1, 2, 3), keepdims=True)
        net = sep.Separator(51)
        loss, grad = net.forward(x, a, target)
        other, swapped = net.forward(x[:, ::-1], a, target[:, ::-1])
        self.assertAlmostEqual(loss, other, places=12)
        for name, weights in net.visual.p.items():
            np.testing.assert_allclose(grad[name], swapped[name], atol=1e-12)
            direction = rng.normal(size=weights.shape)
            base = weights.copy()
            eps = 1e-6
            weights[:] = base+eps*direction
            plus = net.forward(x, a, target)[0]
            weights[:] = base-eps*direction
            minus = net.forward(x, a, target)[0]
            weights[:] = base
            self.assertAlmostEqual((plus-minus)/(2*eps), (direction*grad[name]).sum(), places=6)

    def test_scoring_distinguishes_gain_and_order(self):
        s = np.array([[1., -1., 0., 0.], [0., 0., 1., -1.]])
        np.testing.assert_allclose(dev.scores(2*s, s), [[120, 120], [0, 0]])
        np.testing.assert_allclose(dev.scores(s[::-1], s)[0], [-120, -120])
        np.testing.assert_allclose(dev.scores(s+s[::-1], s), np.zeros((2, 2)), atol=1e-12)

    def test_checkpoint_and_tamper(self):
        with TemporaryDirectory() as td:
            folder = Path(td)/"run"
            result = train.train(folder, 29, 8, 3)
            self.assertTrue(result["resume_equal"])
            model, seed = train.load(folder)
            self.assertEqual(seed, 29)
            self.assertEqual(model.visual.step, 3)
            self.assertEqual(model.visual.param_hash(), result["final"][0])
            with (folder/"visual.npz").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                train.load(folder)


if __name__ == "__main__":
    unittest.main()
