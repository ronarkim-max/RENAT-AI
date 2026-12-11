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


class TestDiagnoseMatchesEvaluate(unittest.TestCase):
    def test_same_acceptance(self):
        import random
        from genesis import invent
        r = random.Random(17)
        laws = [invent.random_law(r) for _ in range(300)]
        self.assertEqual([invent.evaluate(L) is not None for L in laws], [invent.diagnose(L)["accept"] for L in laws])


class TestGbnfShape(unittest.TestCase):
    def test_rules_defined(self):
        import re
        from genesis import law_task
        g = law_task.gbnf()
        defined = set(re.findall(r"^([a-z0-9-]+) ::=", g, re.M))
        self.assertEqual(set(re.findall(r"^(\S+) ::=", g, re.M)), defined)  # llama.cpp: names are [a-zA-Z0-9-] (no underscore)
        used = set(re.findall(r"(?<![\"\\\\a-z0-9-])([a-z][a-z0-9-]*)(?![\"a-z0-9-])", re.sub(r'"(?:[^"\\\\]|\\\\.)*"', "", g)))
        self.assertTrue(used <= defined, used - defined)
