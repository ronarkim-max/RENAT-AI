import unittest
from unittest.mock import Mock

import numpy as np

from genesis import av_active as active
from genesis.av_relation import Relation, RADIUS
from scripts import av_texture as task
from scripts.av_active_eval import Packets, fixture, measure


class AdaptiveChecks(unittest.TestCase):
    def test_features_and_selected_frames_match_dense_path(self):
        model = Relation(21)
        f, tracks, _ = task.render(27, turns=True)
        full = task.features(f, tracks[0])
        np.testing.assert_array_equal(task.visual_features(f), full[0])
        packets = tracks[0].reshape(task.N, -1)
        np.testing.assert_allclose(task.harmonic_features(packets[31]), full[1][31:32])
        for length in (48, 64, 96, 144):
            v, pcm, mask, _ = fixture(91234, length, 3)
            src = Packets(pcm, mask)
            expected = measure(model, v, mask, src, "all_video", 1)
            sparse = active.select(model, v, mask, src.read, budget=0)
            np.testing.assert_array_equal(sparse.candidate, expected.candidate)
            self.assertEqual(expected.interval, sparse.interval)
            self.assertEqual(src.reads, [])

    def test_information_prefers_divergence_over_uniform_predictions(self):
        p = np.array([.5, .5])
        cond = np.array([[[.5, .5], [1., 0.]], [[.5, .5], [0., 1.]]])
        np.testing.assert_allclose(active.information(p, cond), [0., np.log(2)], atol=1e-12)

    def test_query_budget_and_mask_protection(self):
        v, pcm, mask, _ = fixture(91234, 64, 2)
        for name in ("information", "random"):
            src = Packets(pcm, mask)
            output = active.select(Relation(8), v, mask, src.read, budget=3,
                                   threshold=1., strategy=name)
            self.assertEqual(output.reads, tuple(src.reads))
            self.assertLessEqual(len(output.reads), 3)
            self.assertFalse(mask[src.reads].any())
            with self.assertRaises(ValueError):
                src.read(int(np.flatnonzero(mask)[0]))
        with self.assertRaises(ValueError):
            active.select(Relation(8), v, ~mask, threshold=1., budget=2)
        with self.assertRaises(ValueError):
            active.verify(Relation(8), v, mask, lambda _: None, budget=1, minimum=2)

    def test_certainty_cannot_overrule_an_acoustic_contradiction(self):
        v, _, mask, _ = fixture(91725, 64, 2)
        model = Mock()
        n = len(v)-2*RADIUS
        candidates = np.stack([np.arange(n) % 2]*4)
        model.predict.return_value = np.eye(4)[candidates][None], np.array([[0., -80., -80., -80.]])
        fail = active.verify(model, v, mask, lambda _: 2)
        self.assertEqual(fail.reason, "contradicted")
        self.assertIsNone(fail.symbols)
        blank = active.verify(model, v, mask, lambda _: None)
        self.assertEqual(blank.reason, "unusable")
        self.assertIsNone(blank.symbols)
        good = active.verify(model, v, mask, lambda i: (i-RADIUS) % 2)
        self.assertEqual(good.reason, "verified")
        self.assertGreaterEqual(len(good.reads), 4)
        np.testing.assert_array_equal(good.symbols, candidates[0, mask[RADIUS:-RADIUS]])
        candidates[1, mask[RADIUS:-RADIUS]] = 3
        model.predict.return_value = np.eye(4)[candidates][None], np.zeros((1, 4))
        unsure = active.verify(model, v, mask, lambda i: (i-RADIUS) % 2)
        self.assertEqual(unsure.reason, "ambiguous")
        self.assertIsNone(unsure.symbols)

    def test_edge_observations_do_not_cross_the_gap_or_wrap(self):
        v, pcm, mask, _ = fixture(91919, 48, 4)
        source = Packets(pcm, mask, include_edges=True)
        with self.assertRaises(ValueError):
            source.read(3)
        with self.assertRaises(ValueError):
            source.read(12)
        self.assertIn(source.read(47), range(4))
        with self.assertRaises(ValueError):
            source.read(47)
        source = Packets(pcm, mask, include_edges=True)
        checked = active.verify(Relation(9), v, mask, source.read,
                                include_edges=True, minimum=8, budget=8)
        self.assertEqual(tuple(source.reads), checked.reads)
        self.assertTrue(all(4 <= i < 48 and not mask[i] for i in source.reads))

    def test_identical_negative_is_unidentifiable(self):
        from scripts.av_check_eval import examples
        _, mask, _, cases = examples(97227, 48, 4)
        np.testing.assert_array_equal(cases["matched"][~mask], cases["reversed"][~mask])
        self.assertTrue(np.isnan(cases["reversed"][mask]).all())

    def test_batch_checks_all_possible_causal_witnesses_once(self):
        v, pcm, mask, _ = fixture(90121, 48, 3)
        m = Relation(10)
        source = Packets(pcm, mask, include_edges=True)
        checked = active.verify_all(m, v, mask, source.read_many)
        self.assertEqual(len(checked.reads), 20)
        self.assertFalse(mask[source.reads].any())
        self.assertEqual(tuple(source.reads), checked.reads)
        with self.assertRaises(ValueError):
            source.read_many(np.array([6, 7, 8]))
        with self.assertRaises(ValueError):
            Packets(pcm, mask).read_many(np.array([8, 8]))
        with self.assertRaises(ValueError):
            Packets(pcm, mask).read_many(np.array([8, 12]))
        for bad in (np.array([1]), np.full(20, -1)):
            with self.assertRaises(ValueError):
                active.verify_all(m, v, mask, lambda _: bad)
        self.assertEqual(active.verify_all(m, v, mask, lambda _: None).reason, "unusable")
