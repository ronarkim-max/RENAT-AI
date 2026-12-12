"""Independent counterexamples to a single uniform timing adjustment."""
from importlib.util import find_spec
import unittest

import numpy as np

from genesis import artwork as art
from genesis.artwork_events import propose
from genesis.util import ContractError, sha256_bytes
from scripts.artwork_relief import N, WORKS, preview, score


def observed(sound, picture, *, colour=False):
    x, y = np.zeros((N, 2)), np.zeros((N, 3))
    x[list(sound), 0] = 1
    y[list(picture), 0] = 1
    if colour:
        return art.Trace(x, np.zeros_like(y), y[:, 0])
    return art.Trace(x, y)


@unittest.skipUnless(find_spec("scipy"), "optional offline SciPy experiment")
class TestLocalEvents(unittest.TestCase):
    def test_two_passages_respect_intent(self):
        hits = [13, 25, 43, 50, 65, 76, 101, 117, 128, 137, 151, 169]
        shown = [t + (6 if t < 95 else 2) for t in hits]
        trace = observed(hits, shown)
        choice = propose(trace, 2)
        self.assertEqual([(e["picture"], e["delta"]) for e in choice["proposals"]],
                         [(t, -4) for t in shown[:6]])
        self.assertEqual(propose(trace, None)["proposals"], [])
        self.assertEqual(propose(observed(hits, [t+2 for t in hits]), 2)["reason"], "keep")

    def test_ambiguous_periods_and_missing_channels_are_not_permission(self):
        beat = np.arange(10, 181, 6)
        for trace in (observed(beat, beat+3), observed(beat, []), observed([], beat)):
            self.assertFalse(propose(trace, 0)["proposals"])
        with self.assertRaises(ValueError):
            propose(observed(beat, beat), False)
        with self.assertRaises(ValueError):
            propose(observed(beat, beat), 0, cue="colour")

    def test_colour_only_uses_a_different_observation(self):
        _, _, lag, notes = WORKS["pigment"]
        hits = [t for t, _ in notes]
        tr = observed(hits, [t+lag for t in hits], colour=True)
        self.assertFalse(propose(tr, 0)["proposals"])
        self.assertTrue(propose(tr, 0, cue="colour")["proposals"])
        grey = np.full((N, 10, 10, 3), [40, 100, 180], dtype=np.uint8)
        grey[hits] = [180, 100, 40]
        channel = []
        v = art._observe_frames(grey, channel)
        self.assertTrue(np.all(v[:, 2] == 0))
        self.assertGreater(np.ptp(channel), .5)
        off = art.Trace(tr.audio, v, np.asarray(channel))
        self.assertEqual(propose(off, 0, cue="colour")["reason"], "keep")


class TestReliefPreview(unittest.TestCase):
    def test_pin_conflict_collisions_and_protected_ranges(self):
        text = score("pigment")
        receipt = {"media": {"score": sha256_bytes(text.encode())}, "change": [],
                   "screen": {"frames": N, "fps": 24}}
        one = {"proposals": [{"picture": 17, "delta": -4}]}
        self.assertTrue(preview(text, receipt, one, allowed=range(N)).startswith("gesture.values"))
        for other, proposal, cells in (
            (text+"\n", one, range(N)), (text, one, range(16, N)),
            (text, one, set(range(N))-{15}),
            (text, {"proposals": [{"picture": 17, "delta": 8}]}, range(N)),
            (text, {"proposals": one["proposals"]*2}, range(N))):
            with self.assertRaises(ContractError):
                preview(other, receipt, proposal, allowed=cells)
