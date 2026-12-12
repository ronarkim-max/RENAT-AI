"""An editor changes the work while an AI client is deciding. Local scratch host only."""
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from genesis.table_link import Table
from genesis.util import ContractError

ROOT = Path(__file__).resolve().parent.parent
TABLE = Path(os.environ.get("RENAT_TABLE_DIR", ROOT.parent / "Renat-table-v2"))


@unittest.skipUnless((TABLE / "src/host/server.ts").exists() and shutil.which("node"), "Table + node required")
class ConcurrentEdit(unittest.TestCase):
    def test_intervening_human_edit(self):
        spec = importlib.util.spec_from_file_location("local_table", ROOT / "research/genesis/lce/e2e-2026-12-05/run_e2e.py")
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.TABLE = TABLE.resolve()
        with tempfile.TemporaryDirectory() as d:
            proc, client, editor = helper.start(Path(d), True)
            try:
                def clock(seconds):
                    return [{"op": "setClock", "rate_hz": 100, "duration_s": seconds}]
                _, view = client.observe()
                self.assertTrue(editor.command(clock(11), "human length")["ok"])
                result = client.command(clock(9), "AI based on original length")
                self.assertEqual(result.get("code"), "conflict-pending", result)
                self.assertEqual(result["reason"]["code"], "stale")
                self.assertEqual(editor.head()["revision"], view["head"]["revision"] + 1)
                self.assertEqual(client.work()["content"]["clock"]["duration_s"], 11)
                self.assertTrue(client.command(clock(12), "fresh decision")["ok"])
                client.act_view()
                self.assertTrue(editor.command(clock(14), "new length")["ok"])
                act = client.act("clock rate=100 duration=13")
                self.assertEqual(act.get("code"), "conflict-pending", act)
                self.assertEqual(client.work()["content"]["clock"]["duration_s"], 14)
                stale = client.command(clock(16), "separate plan", expected=view["head"])
                self.assertEqual(stale.get("code"), "conflict-pending", stale)
                self.assertTrue(client.act("osc = oscillator(freq=112, amp=0.5)")["ok"])
                for i, mode in enumerate(("act", "probe", "render")):
                    with self.subTest(observation=mode):
                        view_only = Table.from_work(Path(d))
                        if mode == "act":
                            self.assertIn("osc", view_only.act_view())
                        elif mode == "probe":
                            self.assertIn("rms", view_only.probe("osc", "out"))
                        else:
                            self.assertIn("osc", view_only.render()["nodes"])
                        self.assertTrue(editor.command(clock(20+i), "human change")["ok"])
                        stale = view_only.command(clock(30+i), "old measurement")
                        self.assertEqual(stale["reason"]["code"], "stale")
                        self.assertEqual(client.work()["content"]["clock"]["duration_s"], 20+i)
            finally:
                helper.stop(proc)


class LocalOnly(unittest.TestCase):
    def test_origin(self):
        for endpoint in ("http://localhost:1/path", "http://localhost:0", "http://127.0.0.1:70000"):
            with self.assertRaises(ContractError):
                Table(endpoint, "fixture")
        self.assertEqual(Table("http://localhost:2345/", "fixture").url, "http://localhost:2345")


if __name__ == "__main__":
    unittest.main()
