import unittest

import numpy as np

from genesis import av_fusion as net, av_separate as base
from scripts import av_stems as scenes, av_fusion_train as train


class FrequencyFusion(unittest.TestCase):
    def test_input_equal_when_only_the_architecture_changes(self):
        for seed in (scenes.START, scenes.START+1):
            x, a, power = train.example(seed, recipe="plain-balanced")
            y, b, target = train.example(seed, recipe="fusion-balanced")
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(a, b[:, :-1])
            np.testing.assert_array_equal(power, target)
        with self.assertRaises(ValueError):
            train.example(320000, recipe="fusion-modal")

    def test_constant_gain_control_and_symmetry(self):
        v, x, _ = scenes.scene(322001, "unison")
        m = net.Fusion(19)
        fixed = m.separate(v, x, fixed=True)
        np.testing.assert_allclose(fixed, base.Separator(19).separate(v, x), atol=1e-12)
        y = m.separate(v, x)
        np.testing.assert_allclose(y.sum(0), x, atol=1e-14)
        np.testing.assert_allclose(m.separate(v[::-1], x), y[::-1], atol=1e-14)
        np.testing.assert_allclose(m.separate(v*0, x), np.stack([x/2, x/2]), atol=1e-14)

    def test_differentiate_all_paths(self):
        rng = np.random.default_rng(113)
        x = rng.normal(size=(3, 2, 9, 3*len(base.OFFSETS)))
        a = base.unit(rng.normal(size=(3, 9, 6)), -2)[0]
        target = rng.random((3, 2, 9, 5))
        target /= target.sum((1, 2, 3), keepdims=True)
        model = net.Fusion(22)
        loss, *grads = model.forward(x, a, target)
        loss2, *opposite = model.forward(x[:, ::-1], a, target[:, ::-1])
        self.assertAlmostEqual(loss, loss2, places=12)
        for layer, grad, swapped in zip((model.visual, model.gate), grads, opposite):
            for key, weights in layer.p.items():
                np.testing.assert_allclose(grad[key], swapped[key], atol=1e-12)
                direction = rng.normal(size=weights.shape)
                original = weights.copy()
                eps = 1e-6
                weights[:] = original+eps*direction
                plus = model.forward(x, a, target)[0]
                weights[:] = original-eps*direction
                minus = model.forward(x, a, target)[0]
                weights[:] = original
                self.assertAlmostEqual((plus-minus)/(2*eps), (direction*grad[key]).sum(), places=6)

    def test_broadband_never_depends_on_training_bin_selection(self):
        v, x, _ = scenes.scene(320400)
        spec = base.stft(x)
        bins = [18, 5, 76]
        a = net.envelopes(spec)
        b = net.envelopes(spec, bins)
        np.testing.assert_allclose(a[:, bins+[-1]], b, atol=1e-13)
        model = net.Fusion(7)
        pixels = base.visual(v, len(x))[None]
        full = model.forward(pixels, a[None])
        np.testing.assert_allclose(model.forward(pixels, b[None]), full[:, :, bins], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
