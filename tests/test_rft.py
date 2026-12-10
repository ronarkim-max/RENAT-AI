import json
import tempfile
import unittest
from pathlib import Path

from genesis import rft


class _Fake:
    temperature = 0.8

    def __init__(self):
        self.usage = {"prompt": 0, "completion": 0}
        self.n = 0

    def infer(self, request, rules=False):
        self.n += 1
        self.usage["completion"] += 10
        if self.n % 2:  # every other sample is an invalid plan (dangling route)
            return {"plan": {"laws": [], "media": [{"id": "m", "type": "light"}], "routes": [["x.out", "m.intensity"]]}}
        return {"plan": {"sources": [{"id": "da", "shape": "const", "base": 0.5}, {"id": "db", "shape": "ramp", "base": 0, "peak": 1.5, "t0": 0.5}],
                         "laws": [{"id": "eco", "kind": "resource_competition"}],
                         "media": [{"id": "lamp", "type": "light"}, {"id": "img", "type": "particle_video"}],
                         "routes": [["da.out", "eco.demand_a"], ["db.out", "eco.demand_b"], ["eco.share_a", "lamp.intensity"], ["eco.share_b", "img.density"]]}}


class TestRFT(unittest.TestCase):
    def test_dev_set_disjoint_from_locked(self):
        r = rft.check_disjoint(rft.dev_cases())
        self.assertEqual(r["overlap"], 0)
        self.assertEqual(r["dev_families"], 20)
        held = [c for c in rft.dev_cases() if c["family"] in rft.HELDOUT_FAMILIES]
        self.assertEqual(len(held), 12)  # held-out families keep only their two original briefs

    def test_sample_keeps_failures_and_select_keeps_best_verified(self):
        cases = [c for c in rft.dev_cases() if c["family"].startswith("D01") and c["id"].endswith(("-v0", "-v1"))]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            rows = rft.sample(_Fake(), cases, 2, rules=True, out_path=out, log=lambda *_: None)
            self.assertEqual(len(out.read_text().splitlines()), 4)  # every attempt recorded
            self.assertEqual(sum(not r["grade"]["valid"] for r in rows), 2)
            sel = rft.select(rows, threshold=0.6, system="S")
            self.assertEqual(len(sel), 2)
            self.assertEqual(sel[0]["provenance"]["score"], 1.0)
            json.loads(sel[0]["messages"][2]["content"])


if __name__ == "__main__":
    unittest.main()
