"""Counterexamples use only the synthetic PCM / RGB data generated below."""
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from genesis import artwork as art
from genesis.experience import ExperienceRegistry
from genesis.util import ContractError, sha256_file

RIGHTS = dict(license="self-generated", consent=True, uses=["analysis", "train"])


def fixture(d):
    # Every attack is visible and played in antiphase on the two channels.
    n, sr, fps, size = 256, 4800, 24, 32
    peaks = np.zeros(n)
    peaks[[10, 19, 33, 46, 64, 81, 87, 102, 126, 143, 159, 170, 192, 205, 211, 227, 245]] = .8
    audio = (peaks[:, None]*np.sin(np.arange(sr//fps)*.56)).ravel()
    stereo = (np.stack((audio, -audio), 1) * 32767).astype("<i2")
    with wave.open(str(d/"master.wav"), "wb") as w:
        w.setparams((2, 2, sr, 0, "NONE", "not compressed"))
        w.writeframes(stereo.tobytes())
    rgb = np.zeros((n, size, size, 3), dtype=np.uint8)
    rgb[:, :4, :4] = 200
    rgb[peaks > 0, :22, :22] = 200
    (d/"screen.rgb").write_bytes(rgb.tobytes())
    (d/"score.act").write_bytes(b"synthetic clock\n")
    score = sha256_file(d/"score.act")
    head = dict(workId="study-"+score[:16], hash="c"*64, revision=1, branch="main")
    r = dict(schema="renat.study/1", origin="tool:study", base=head, head=head, change=[],
             replay=dict(reopened=True, sameWav=True, undoRedo=None),
             media=dict(wav=sha256_file(d/"master.wav"), rgb=sha256_file(d/"screen.rgb"), score=score, edit=None),
             sound=dict(sr=sr, channels=2, bits=16, clipped=0, batchPeakError=0.),
             screen=dict(format="rgb24", width=size, height=size, frames=n, visibleFrames=n, fps=fps))
    (d/"observation.json").write_text(json.dumps(r))
    return r


class Study(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.r = fixture(self.d)
        self.reg = ExperienceRegistry(self.d/"registry.jsonl")

    def record(self, rights=RIGHTS, expected=None):
        return art.record_calibration(self.reg, self.d, "sync", rights=rights,
                                      expected_score=expected or self.r["media"]["score"])

    def test_roles_and_exposure(self):
        for rights in (dict(RIGHTS, consent=False), dict(RIGHTS, consent="yes"),
                       dict(RIGHTS, uses=["analysis"]), dict(RIGHTS, license="user-owned")):
            with self.assertRaises(ContractError):
                self.record(rights=rights)
        with self.assertRaises(ContractError):
            self.record(expected="d"*64)
        self.assertEqual(self.reg.verify(), 0)
        entry = self.record()
        _, meta = art.train(self.reg)
        self.assertEqual(meta["inputs"], [entry["hash"]])
        dev = dict(entry, split="dev", id="never-train", family="test", media={"wav": "a"*64}, features=[])
        self.reg.append(dev)
        self.assertEqual(art.train(self.reg)[1]["sha256"], meta["sha256"])
        self.reg.append(dict(dev, id="same-file-another-family", media={"wav": entry["media"]["wav"]}))
        with self.assertRaisesRegex(ContractError, "overlaps"):
            art.train(self.reg)

    def test_media_evidence(self):
        for mutate in (lambda r: r["replay"].update(sameWav="false"),
                       lambda r: r["replay"].update(reopened=1),
                       lambda r: r["screen"].update(visibleFrames=1),
                       lambda r: r["screen"].update(fps=48),
                       lambda r: r["sound"].update(clipped=3),
                       lambda r: r["head"].update(workId="other"),
                       lambda r: r.update(change=["bad-edit"]), lambda r: r.update(origin="human")):
            rec = fixture(self.d)
            mutate(rec)
            (self.d/"observation.json").write_text(json.dumps(rec))
            with self.assertRaises(ContractError):
                self.record()
        for name in ("score.act", "screen.rgb", "master.wav"):
            fixture(self.d)
            path = self.d/name
            data = path.read_bytes()
            path.write_bytes(data[:-1]+bytes([data[-1]^1]))
            with self.assertRaises(ContractError):
                self.record()
        self.assertEqual(self.reg.verify(), 0)

    def test_antiphase_and_counterintent(self):
        self.record()
        trace, _ = art.read_study(self.d)
        self.assertGreater(trace.audio[:, 0].max(), .4)
        net, _ = art.train(self.reg)
        obs = art.infer(art.shifted(trace, 3), net)
        self.assertEqual(obs["lag"], 3)
        self.assertEqual(art.critique(obs, 3)["action"], "keep")
        decision = art.critique(obs, 0)
        self.assertEqual(decision["delta"], -3)
        self.assertEqual(art.delay_edit(art.critique(obs, None), current=.5, fps=24, maximum=1), "")
        with self.assertRaises(ContractError):
            art.delay_edit(decision, current=.01, fps=24, maximum=1)
        for a, v in [(trace.audio*0, trace.visual), (trace.audio, trace.visual*0)]:
            self.assertIsNone(art.infer(art.Trace(a, v), net)["lag"])

    def test_do_not_shift_a_correct_tail_or_guess_a_repeated_beat(self):
        self.record()
        trace, _ = art.read_study(self.d)
        net, _ = art.train(self.reg)
        picture = art.shifted(trace, 4).visual
        picture[178:] = trace.visual[178:]
        changed = art.Trace(trace.audio, picture)
        self.assertEqual(art.infer(changed, net, sections=False)["lag"], 4)
        verdict = art.infer(changed, net)
        self.assertIn("inconsistent-sections", verdict["reasons"])
        self.assertEqual(art.critique(verdict, 0)["action"], "abstain")
        beat = ((np.arange(len(trace.audio)) % 4) == 1).astype(float)
        repeated = art.Trace(np.stack([beat]*2, 1), np.stack([beat]*3, 1))
        self.assertIn("weak-or-ambiguous", art.infer(repeated, net)["reasons"])
