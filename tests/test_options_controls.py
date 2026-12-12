"""No use of the evaluation suite. Full input-domain equivalence on tiny discrete predictions."""
import unittest

import numpy as np

from genesis import av_options as net
from scripts import av_quartet as score, av_score
from scripts.av_context_control import fit_lookup, index, triples


class Controls(unittest.TestCase):
    def test_discrete_pack(self):
        codes = np.indices((4, 4, 4)).reshape(3, 64).T
        codes = codes[(np.arange(64)[:, None] + np.arange(9)) % 64]
        for seed in (17, 29, 41):
            model = net.Options(seed)
            book = net.compile_choices(model)
            self.assertEqual(len(book), 64)
            x = np.eye(4)[codes].reshape(len(codes), 9, 12)
            np.testing.assert_array_equal(net.predict_codes(book, codes), model.forward(x).argmax(-1))
        for wrong in (codes-1, codes+1, codes+.1, codes[:, :8]):
            with self.assertRaises(ValueError):
                net.predict_codes(book, wrong)
        with self.assertRaises(ValueError):
            net.predict_codes(book[:-1], codes)
        model.heads.p["W2"].fill(0)
        with self.assertRaises(ValueError):
            net.compile_choices(model)

    def test_retrieval_and_roundtrip(self):
        frames, audio, truth = score.render(0)
        v, a = av_score.observe(frames, audio[0, :7], four=True)
        codes = net.retrieve_codes(v[None], a[None])
        np.testing.assert_array_equal(triples(net.retrieve(v[None], a[None])), codes)
        names = net.timbre_names(codes)
        self.assertTrue((names.encode(codes)[..., 1] == 0).all())
        np.testing.assert_array_equal(names.decode(names.encode(truth[None])), truth[None])
        mixed = codes.copy()
        mixed[0, 0, 1] = (mixed[0, 0, 1]+1) % 4
        with self.assertRaises(ValueError):
            net.timbre_names(mixed)

    def test_exchangeable_codes(self):
        codes = np.array([[[3, 2, 0], [1, 2, 0], [0, 2, 3]]]*3).reshape(1, 9, 3)
        # Relabel the observations only, independently of the answer.
        for perm in net.PERMS:
            mapped = perm[codes]
            np.testing.assert_array_equal(net.timbre_names(mapped).encode(mapped),
                                          net.timbre_names(codes).encode(codes))

    def test_lookup_never_guesses_missing_keys(self):
        x, y = score.batch(0, 16)
        table, _ = fit_lookup(x, y[:, [2, 0, 3, 1]])
        self.assertTrue((table[index(x)] >= 0).all())
        self.assertTrue((table[~np.isin(np.arange(64), index(x))] == -1).all())


if __name__ == "__main__":
    unittest.main()
