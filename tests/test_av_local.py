import unittest
import numpy as np

from genesis import av_local as layer, av_separate as base
from scripts import av_local_train as train


class TemporalMask(unittest.TestCase):
    def test_moving_sums_exact_boundaries(self):
        x = np.arange(3*10*5).reshape(3, 10, 5).astype(float)
        for radius in (1, 3, 10, 20):
            expected = np.stack([x[:, max(0,i-radius):i+radius+1].sum(1)
                                 for i in range(10)], axis=1)
            np.testing.assert_allclose(layer._sum(x, radius), expected)

    def test_masks_swap_conserve_and_match_train(self):
        rng = np.random.default_rng(115)
        v = rng.random((2, 24, 9, 9))
        s = rng.normal(size=(2, 48000))*.1
        x = s.sum(0)
        net = layer.Local(6)
        a, b = [train.sample(v, x, s, 523, mode) for mode in ("global", "local")]
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[0][..., :14], b[0][..., :14])
        np.testing.assert_array_equal(a[0][..., 14:18], a[0][..., 10:14])
        self.assertGreater(float(abs(b[0][..., 14:18]-b[0][..., 10:14]).max()), .01)
        for mode in ("global", "local"):
            y = net.separate(v, x, mode=mode)
            np.testing.assert_allclose(y.sum(0), x, atol=1e-14)
            np.testing.assert_allclose(y, net.separate(v[::-1], x, mode=mode)[::-1], atol=1e-13)
            half = net.separate(v*0, x, mode=mode)
            np.testing.assert_allclose(half, np.stack([x/2,x/2]), atol=1e-14)

    def test_silence_and_failure_modes(self):
        z = np.zeros((2, 12, 7, 7))
        y = np.zeros(24000)
        net = layer.Local(7)
        self.assertFalse(net.separate(z,y).any())
        for v, x in ((z[:, :-3], y), (z-1,y), (z, y[None,:])):
            with self.assertRaises(ValueError):
                net.separate(v,x)
        with self.assertRaises(ValueError):
            net.separate(z,y,bins=base.HOP+2)

    def test_gradient(self):
        net = layer.Local(17)
        rng = np.random.default_rng(37)
        x = rng.random((2, 61, layer.WIDTH))
        y = rng.random(61)
        loss, grad = net.forward(x, y)
        self.assertAlmostEqual(loss, net.forward(x[::-1], 1-y)[0], places=12)
        for key,w in net.masker.p.items():
            a = w.copy()
            direction = rng.normal(size=w.shape)
            w[:] = a + 1e-6*direction
            plus = net.forward(x,y)[0]
            w[:] = a - 1e-6*direction
            minus = net.forward(x,y)[0]
            w[:] = a
            self.assertAlmostEqual((plus-minus)/2e-6, (direction*grad[key]).sum(), places=6)


if __name__ == "__main__":
    unittest.main()
