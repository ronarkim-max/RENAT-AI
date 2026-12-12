import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from genesis import works
from genesis.av_timing import _rms as av_rms, observe
from scripts.av_timing_dev import accents, corrected_copy, decode, noisy_accents


class Timing(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros(144)
        self.v[[18, 35, 48, 77, 105, 130]] = 1
        self.frames = self.v[:, None, None]

    def test_signed_lag_and_opposite_polarity(self):
        for lag in [-7, -1, 0, 1, 7]:
            a = np.repeat(np.roll(self.v, lag), 100)
            r = observe(self.frames, np.stack([a, -a], axis=1), 25, 2500)
            self.assertEqual(r["lag_frames"], lag)
            self.assertEqual(r["lag_ms"], lag * 40)
            self.assertEqual(r["mode"], "brightness")
            json.dumps(r, allow_nan=False)

    def test_fractional_clock_and_shorter_audio(self):
        # A truncated last sample interval is not stretched to fit the video.
        edges = np.arange(142) * 22050 // 24
        pcm = np.repeat(self.v[:141], np.diff(edges))
        r = observe(self.frames, pcm, 24, 22050)
        self.assertEqual((r["frames_used"], r["lag_frames"]), (141, 0))
        self.assertEqual(observe(self.frames, pcm[:-1], 24, 22050)["frames_used"], 140)

    def test_motion_without_luma_change(self):
        # A bright dot changes sides at each accent and stays there.
        x = np.cumsum(self.v) % 2
        frames = np.column_stack([x, 1 - x])[:, None, :].astype(np.uint8)
        r = observe(frames, np.roll(self.v, -3), 24, 24)
        self.assertEqual((r["mode"], r["lag_frames"]), ("motion", -3))

    def test_abstentions(self):
        periodic = np.arange(144) % 6 == 0
        sparse = self.v.copy()
        sparse[50:] = 0
        sparse[20:] *= .3
        for v, a, reason in [
            (self.v, self.v * 1e-6, "quiet"),
            (self.v, self.v[:20], "short"),
            (self.v, np.roll(self.v, 8), "boundary"),
            (periodic, periodic, "ambiguous"),
            (sparse, sparse * (np.arange(144) < 20), "sparse_pairs"),
            (self.v * 0, self.v, "sparse_picture"),
        ]:
            r = observe(v[:, None, None], a, 24, 24)
            self.assertEqual((r["status"], r["lag_frames"]), (reason, None))

    def test_subframe_energy_at_fractional_rate(self):
        # Each sample belongs to exactly one quarter-frame bin.
        pcm = np.random.default_rng(12).normal(size=(22050, 2)).astype(np.float32)
        rms = av_rms(pcm, 96, 96, 22050)
        expected = [np.sqrt(np.mean(pcm[i*22050//96:(i+1)*22050//96].astype(float)**2))
                    for i in range(96)]
        np.testing.assert_allclose(rms, expected, rtol=1e-12)

    def test_noisy_render(self):
        plan, lag = noisy_accents(101)
        with tempfile.TemporaryDirectory() as td:
            case = dict(id="noisy", brief="paired accents", seed=101, duration_s=6)
            r = works.render_plan(plan, case, Path(td), probe_timing=True)
        self.assertEqual(r["av_timing"]["mode"], "two_frame")
        self.assertEqual(r["av_timing"]["lag_frames"], lag)

    def test_invalid(self):
        for v, a, fps in [(self.frames, self.v, 0), (self.v, self.v, 24),
                          (self.frames, np.full(144, np.nan), 24),
                          (self.frames, np.zeros((144, 3)), 24)]:
            with self.assertRaises(ValueError):
                observe(v, a, fps, 24)


class Render(unittest.TestCase):
    def test_terminal_mix(self):
        mono = np.array([1., -1.], np.float32)
        stereo = np.column_stack([mono, np.zeros_like(mono)])
        out = {"outputs": {"a.audio": mono, "b.audio": stereo}}
        kinds = {"a": "sound", "b": "sound"}
        self.assertIsNone(works._mix(out, {}, []))
        np.testing.assert_allclose(works._mix(out, {"a": "sound"}, []), .9 * mono)
        y = works._mix(out, kinds, [{"from": "a.audio", "to": "b.audio"}])
        np.testing.assert_allclose(y, .9 * stereo)
        mixed = works._mix(out, kinds, [])
        np.testing.assert_allclose(mixed[:, 1], mixed[:, 0] / (1 + np.sqrt(2)), rtol=1e-6)
        np.testing.assert_array_equal(stereo[:, 0], mono)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_encoded_work(self):
        case = dict(id="accents", brief="paired accents", seed=3, duration_s=6)
        with tempfile.TemporaryDirectory() as td:
            plan = accents(3, 5)
            r = works.render_plan(plan, case, Path(td), probe_timing=True)
            path = Path(td) / "work.mp4"
            channels = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                                "-show_entries", "stream=channels", "-of", "csv=p=0", str(path)])
            self.assertEqual(int(channels), 2)
            frames, audio = decode(path)
            self.assertEqual(r["av_timing"]["lag_frames"], 5)
            measured = observe(frames, audio, 24, 22050)
            self.assertEqual(measured["lag_frames"], 5)
            candidate = corrected_copy(plan, measured)
            self.assertEqual(plan, accents(3, 5))
            works.render_plan(candidate, case, Path(td) / "candidate")
            fixed = decode(Path(td) / "candidate" / "work.mp4")
            self.assertEqual(observe(*fixed, 24, 22050)["lag_frames"], 0)
            power = np.mean(audio[:6*22050].reshape(2, -1, 2) ** 2, axis=1)
            self.assertTrue(np.all(np.diag(power) > 100 * np.diag(power[:, ::-1])))
