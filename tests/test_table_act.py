"""Genesis ↔ Renat Table: Act (short text over the work graph), probe, Faust — the RENAT AI side."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from genesis.table_link import Table
from genesis.util import ContractError

REPO = Path(__file__).resolve().parent.parent
TABLE = Path(os.environ.get("RENAT_TABLE_DIR", REPO.parent / "Renat-table-v2"))
HAS_ACT = (TABLE / "src/core/act.ts").exists()

KS = 'import("stdfaust.lib");\nfreq = hslider("freq", 220, 50, 1000, 0.01);\ngate = button("gate");\nprocess = no.noise * en.ar(0.001, 0.005, gate) : pm.ks(pm.f2l(freq), 0.4) * 0.3 <: _, _;'


class ActPolicy(unittest.TestCase):
    def test_agent_cannot_claim_human(self):
        with self.assertRaises(ContractError):
            Table("http://127.0.0.1:1", "t").act("x.freq = 1", origin="human")


@unittest.skipUnless(HAS_ACT and shutil.which("node"), "Renat Table V2 with Act + node needed")
class ActEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="genesis-act-")
        work = os.path.join(cls.dir, "w")
        make = ("import { WorkStore } from '%s/src/core/store.ts'; WorkStore.create(process.argv[1], 'act', 'Act link').close()" % TABLE.resolve().as_posix())
        subprocess.run(["node", "--input-type=module", "-e", make, work], check=True)
        cls.srv = subprocess.Popen(["node", str(TABLE / "src/host/server.ts"), work, "--port", "0"], stdout=subprocess.PIPE, text=True)
        cls.srv.stdout.readline()
        cls.t = Table.from_work(work)

    @classmethod
    def tearDownClass(cls):
        cls.srv.terminate()
        cls.srv.wait(10)

    def test_sky_and_negative_ramp(self):
        """The studio's sky written in Act by the agent; its daylight is a signal the probe reads. A negative ramp
        (allowed by the grammar; Table's reader refused it before 2026-12-12) now reads: written by an agent it is
        not a syntax error but a time range, which is the person's, so it waits as a candidate."""
        t = self.t
        r = t.act("clock rate=100 duration=2 audio=48000\nform = sweep_tube()\n"
                  "sky = mesh_view(render=studio, environment=sky, sun_elevation=40, sun_azimuth=-60)\nform -> sky.mesh\n")
        self.assertTrue(r.get("ok"), r)
        self.assertRegex(t.probe("sky", "daylight_now", 2), r"^sky\.daylight_now ")
        ramp = t.act("sky.sun_azimuth @ 0..2 ramp -60..-120")
        self.assertEqual(ramp.get("code"), "conflict-pending", ramp)
        self.assertEqual(ramp["reason"]["code"], "forbidden")

    def test_films_read_only(self):
        """Films are listed and read by the agent; making one is the person's (the host refuses the agent)."""
        t = self.t
        self.assertEqual(t.films(), [])
        head = t.work()["head"]
        r = t._req("/api/film", {"node": "x", "fps": 10, "width": 16, "height": 16, "revision": head["revision"], "hash": head["hash"]})
        self.assertEqual(r.get("http_status"), 403, r)
        with self.assertRaises(ContractError):
            t.film_file("nope", "film.mp4")

    def test_write_read_measure(self):
        t = self.t
        self.assertIn("faust", t.act_spec())
        self.assertRegex(t.act_grammar(), r"(?m)^add ::= ")
        r = t.act("clock rate=200 duration=2 audio=48000\npulse = oscillator(freq=2, shape=square, amp=0.5, offset=0.5)\n"
                  "pitch = steps(values=\"220 330\")\nks = faust(code=%s)\nspk = audio_out(gain=0.5)\n"
                  "pulse -> ks.k2; pulse -> pitch.clock; pitch.value -> ks.k1\nks.out1 -> spk.left; ks.out2 -> spk.right" % json.dumps(KS))
        self.assertTrue(r.get("ok"), r)
        self.assertIn("+ks", r["digest"])
        view = t.act_view(["ks"], 1)
        self.assertRegex(view, r"(?m)^ks = faust\(code=")
        line = t.probe("ks", "out1", 4)
        self.assertRegex(line, r"^ks\.out1 audio 48000/s 2s \| rms -?\d+dB")
        # two drafts measured without changing the work (dry + probe), then the chosen one
        head = t.work()["head"]
        dark = t.act("ks.code = %s" % json.dumps(KS.replace("0.4)", "0.9)")), dry=True, probe=["ks.out1"])
        bright = t.act("ks.code = %s" % json.dumps(KS.replace("* 0.3 <:", "* 0.3 : ef.cubicnl(0.6, 0) <:")), dry=True, probe=["ks.out1"])
        self.assertEqual(t.work()["head"], head)
        zc = lambda s: int(re.search(r"zc (\d+)Hz", s).group(1))
        self.assertGreater(zc(bright["probes"][0]), zc(dark["probes"][0]))
        self.assertTrue(t.faust_check(KS)["ok"])
        self.assertFalse(t.faust_check("process = os.osc(;")["ok"])
        # a physical model from Faust's libraries (it calls sinf, powf, …), its controls wired by name
        mar = 'import("stdfaust.lib");\nf = hslider("freq",220,40,2000,0.01);\ng = button("gate");\nprocess = pm.marimba(f, 1, 7000, 0.25, 0.8, g) * 0.5 <: _, _;'
        r2 = t.act("mar = faust(code=%s)\npulse -> mar.gate; pitch.value -> mar.freq\nmar.out1 -> spk.left" % json.dumps(mar))
        self.assertTrue(r2.get("ok"), r2)
        self.assertRegex(t.act_view(["mar"], 1), r"(?m)^pulse\.out -> mar\.gate$")
        self.assertRegex(t.probe("mar", "out1", 4), r"rms -[1-5]?\ddB")
        png, axes = t.look("mar", "out1", 0.5, 1.5)
        self.assertEqual(png[1:4], b"PNG")
        self.assertEqual((axes["from_s"], axes["to_s"]), (0.5, 1.5))
        wav, _ = t.listen("mar", "out1", 0.5, 1.5)
        self.assertEqual(wav[:4], b"RIFF")
        bad = t.act("ks.nope = 1")
        self.assertFalse(bad.get("ok"))
        self.assertEqual(bad["errors"][0]["line"], 1)


if __name__ == "__main__":
    unittest.main()
