import unittest


class TestReplayPrompts(unittest.TestCase):
    def test_disjoint_from_forgetting_probes(self):
        from genesis import replay, rft
        ps = replay.prompts()
        self.assertEqual(len(ps), len(set(ps)))

        def grams(s, n=5):
            w = s.split()
            return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
        probe = set().union(*[grams(x["q"]) for x in rft.general_probe_v2()], *[grams(x["q"]) for x in rft.general_probe()])
        self.assertEqual([p for p in ps if grams(p) & probe], [])
        self.assertFalse(any(b in p for p in ps for b in replay.BANNED))
